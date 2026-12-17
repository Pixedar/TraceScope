"""
Small controlled benchmark: raw embeddings vs optional explicit preprocessing.

Four kinds of sentence pairs, 16 of each:
  paraphrase     same meaning, different words (should stay similar)
  negation       one statement negates the other
  role reversal  same words, agent and patient swapped
  context        the same sentence after two different preceding steps

For every mode the script reports the mean cosine similarity of each kind and
an AUC: the probability that a paraphrase pair is more similar than a contrast
pair (1.0 = paraphrases always rank above contrasts, 0.5 = no separation).
Useful preprocessing raises the AUCs without lowering paraphrase similarity.
Similarity levels are not comparable across modes; the AUCs are.

Modes:
  raw             the text as it is (TraceScope's default)
  context prefix  preceding step + text, no LLM (a simple baseline)
  explicit        text + LLM restatement (embedding_preprocessing="explicit")
  restatement     the LLM restatement alone

Usage:
    python examples/explicit_preprocessing_benchmark.py
    python examples/explicit_preprocessing_benchmark.py --show 4 --json results.json

Needs an OpenAI key: 128 short LLM requests (cached in the TraceScope cache)
and a few hundred embeddings.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tracescope import TraceScopeConfig
from tracescope.providers.embedding import OpenAIEmbedding
from tracescope.providers.explicit import ExplicitContextEmbedding
from tracescope.storage.cache import LLMResponseCache

PARAPHRASE = [
    ("The committee postponed the vote until next week.", "The vote was pushed back by the committee to the following week."),
    ("She could not find her keys this morning.", "This morning, her keys were nowhere to be found."),
    ("The model's accuracy improved after we cleaned the data.", "Cleaning the data led to better accuracy for the model."),
    ("He agreed to the proposal after a long discussion.", "After discussing it at length, he accepted the proposal."),
    ("The bridge was closed because of the storm.", "The storm forced the bridge to close."),
    ("The test failed because the file path was wrong.", "An incorrect file path caused the test to fail."),
    ("I think the second answer is correct.", "In my view, the second answer is the right one."),
    ("The company hired twenty new engineers this year.", "This year the firm took on twenty additional engineers."),
    ("The patient's fever went down overnight.", "Overnight, the patient's temperature dropped."),
    ("We should check the units before adding the numbers.", "Before summing the values, the units need to be verified."),
    ("The train arrived ten minutes late.", "The train got in ten minutes behind schedule."),
    ("After reading the report, he changed his opinion.", "Reading the report made him change his mind."),
    ("Prices rose sharply in the last quarter.", "In the final quarter, prices increased steeply."),
    ("The function returns an empty list when the input is invalid.", "Given invalid input, the function gives back an empty list."),
    ("The defendant was found guilty of fraud.", "The court convicted the defendant of fraud."),
    ("Most students finished the exam early.", "The majority of the students completed the test ahead of time."),
]

NEGATION = [
    ("The drug reduced the patients' symptoms.", "The drug did not reduce the patients' symptoms."),
    ("That explains why he changed his decision.", "That doesn't explain why he changed his decision."),
    ("The test passed on the first run.", "The test did not pass on the first run."),
    ("The witness saw the driver leave the scene.", "The witness never saw the driver leave the scene."),
    ("This step is necessary for the proof.", "This step is not necessary for the proof."),
    ("The company will raise its prices next year.", "The company will not raise its prices next year."),
    ("She trusts the new manager.", "She does not trust the new manager."),
    ("The results support the hypothesis.", "The results do not support the hypothesis."),
    ("The answer is correct.", "The answer is incorrect."),
    ("He remembered to lock the door.", "He forgot to lock the door."),
    ("The bridge is safe to cross.", "The bridge is not safe to cross."),
    ("All of the samples were contaminated.", "None of the samples were contaminated."),
    ("The patch fixes the memory leak.", "The patch does not fix the memory leak."),
    ("I agree with the reviewer's conclusion.", "I disagree with the reviewer's conclusion."),
    ("The equation has a real solution.", "The equation has no real solution."),
    ("The meeting was useful.", "The meeting was not useful."),
]

ROLE_REVERSAL = [
    ("The dog bit the man.", "The man bit the dog."),
    ("The company acquired the startup.", "The startup acquired the company."),
    ("Alice paid Bob for the car.", "Bob paid Alice for the car."),
    ("The teacher criticized the student.", "The student criticized the teacher."),
    ("The police officer followed the suspect.", "The suspect followed the police officer."),
    ("The parser calls the validator before returning.", "The validator calls the parser before returning."),
    ("The cat chased the mouse into the kitchen.", "The mouse chased the cat into the kitchen."),
    ("The server sends updates to the client.", "The client sends updates to the server."),
    ("Germany defeated Brazil in the final.", "Brazil defeated Germany in the final."),
    ("The landlord sued the tenant.", "The tenant sued the landlord."),
    ("The doctor warned the nurse about the error.", "The nurse warned the doctor about the error."),
    ("The predator hunts the prey at night.", "The prey hunts the predator at night."),
    ("The manager blamed the engineer for the outage.", "The engineer blamed the manager for the outage."),
    ("The bank lent money to the government.", "The government lent money to the bank."),
    ("The first variable depends on the second.", "The second variable depends on the first."),
    ("The reviewer rejected the author's claim.", "The author rejected the reviewer's claim."),
]

# (text, preceding step A, preceding step B)
CONTEXT = [
    ("That explains why he changed his decision.",
     "New evidence showed that the defendant was abroad on the night of the crime.",
     "His sister had offered him a large sum of money the day before."),
    ("So the answer must be 12.",
     "The two numbers add up to 20 and differ by 4; we need the larger one.",
     "There are 3 boxes with 4 apples in each box; we need the total number of apples."),
    ("It is too high.",
     "We measured the patient's blood pressure this morning.",
     "The contractor's quote for the new roof arrived today."),
    ("She finally accepted it.",
     "The university offered her a full scholarship.",
     "The doctors told her that the illness was terminal."),
    ("This step fails.",
     "We divide both sides by x, but x can be zero.",
     "The deployment script copies the files to a server that has no disk space left."),
    ("They reversed the decision.",
     "The appeals court reviewed the lower court's ruling on the merger.",
     "The parents had grounded their son for a month."),
    ("He was right.",
     "The forecaster predicted heavy rain for Saturday.",
     "The engineer warned that the bridge cables were corroded."),
    ("It worked.",
     "We restarted the router.",
     "The new vaccine was tested in a trial with ten thousand volunteers."),
    ("That was a mistake.",
     "I sold all my shares the day before the price doubled.",
     "The referee awarded a penalty although no player had touched the striker."),
    ("The number went up.",
     "The unemployment figures for March were released today.",
     "The count of active users after the redesign was reported today."),
    ("We should keep it.",
     "A stray kitten has been sleeping on our porch for a week.",
     "The old clause in the contract protects us from late payments."),
    ("Now it makes sense.",
     "The error only appears when the input list is empty.",
     "Her strange behaviour started right after she lost her job."),
    ("It dropped sharply.",
     "The patient's oxygen saturation was monitored overnight.",
     "The company's share price was watched closely after the earnings call."),
    ("They didn't agree.",
     "The two referees discussed whether the goal was offside.",
     "The two countries negotiated over the border dispute."),
    ("I'll take the second one.",
     "The waiter described two desserts: a lemon tart and a chocolate cake.",
     "The recruiter offered two jobs: one in Berlin and one in Tokyo."),
    ("This changes everything.",
     "The DNA test showed that the suspect was not at the scene.",
     "The new telescope image showed water on the planet's surface."),
]

KINDS = ["paraphrase", "negation", "role reversal", "context"]
MODES = ["raw", "context prefix", "explicit", "restatement"]


def pairs_by_kind():
    """Each pair as ((text_a, context_a), (text_b, context_b))."""
    return {
        "paraphrase": [((a, None), (b, None)) for a, b in PARAPHRASE],
        "negation": [((a, None), (b, None)) for a, b in NEGATION],
        "role reversal": [((a, None), (b, None)) for a, b in ROLE_REVERSAL],
        "context": [((t, ca), (t, cb)) for t, ca, cb in CONTEXT],
    }


def auc(pos, neg):
    """P(paraphrase similarity > contrast similarity), ties count half."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def main():
    parser = argparse.ArgumentParser(description="Raw vs explicit preprocessing benchmark")
    parser.add_argument("--embedding-model", default="text-embedding-3-large")
    parser.add_argument("--llm-model", default=None, help="restatement model (default: config llm_model)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--show", type=int, default=0, help="print N example restatements")
    parser.add_argument("--json", default=None, help="save all similarities to this file")
    args = parser.parse_args()

    config = TraceScopeConfig()
    base = OpenAIEmbedding(api_key=config.openai_api_key, model=args.embedding_model)
    llm = config.create_llm_provider(model_override=args.llm_model)
    cache = LLMResponseCache(config.cache_db_path, config.cache_enabled)
    explicit = ExplicitContextEmbedding(base, llm, cache=cache)
    restatement = ExplicitContextEmbedding(base, llm, cache=cache, include_original=False)

    kinds = pairs_by_kind()
    items = [side for kind in KINDS for pair in kinds[kind] for side in pair]
    texts = [t for t, _ in items]
    contexts = [c for _, c in items]

    strings = {
        "raw": texts,
        "context prefix": [f"{c}\n\n{t}" if c else t for t, c in items],
        "explicit": explicit.prepare(texts, contexts),
        "restatement": restatement.prepare(texts, contexts),
    }
    unique = sorted({s for mode in MODES for s in strings[mode]})
    vecs = base.embed_batch(unique)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    index = {s: i for i, s in enumerate(unique)}

    sims = {}
    for mode in MODES:
        flat = [index[s] for s in strings[mode]]
        a, b = vecs[flat[0::2]], vecs[flat[1::2]]
        all_sims = (a * b).sum(axis=1)
        sims[mode], start = {}, 0
        for kind in KINDS:
            n = len(kinds[kind])
            sims[mode][kind] = all_sims[start:start + n]
            start += n

    contrasts = KINDS[1:]
    print(f"\nEmbedding model: {args.embedding_model}   restatement model: {llm.model_name()}   "
          f"pairs per kind: {len(PARAPHRASE)}\n")
    print("| mode | paraphrase sim | negation sim | role sim | context sim "
          "| AUC negation | AUC role | AUC context | AUC all |")
    print("|---|---|---|---|---|---|---|---|---|")
    overall = {}
    for mode in MODES:
        s = sims[mode]
        aucs = [auc(s["paraphrase"], s[k]) for k in contrasts]
        overall[mode] = auc(s["paraphrase"], np.concatenate([s[k] for k in contrasts]))
        print(f"| {mode} | " + " | ".join(f"{s[k].mean():.3f}" for k in KINDS) + " | "
              + " | ".join(f"{a:.2f}" for a in aucs) + f" | {overall[mode]:.2f} |")

    # Bootstrap over pairs (same resamples for every mode) for the pooled AUC.
    rng = np.random.default_rng(0)
    para_n, con_n = len(PARAPHRASE), sum(len(kinds[k]) for k in contrasts)
    boot = {m: [] for m in MODES}
    for _ in range(args.bootstrap):
        pi, ci = rng.integers(0, para_n, para_n), rng.integers(0, con_n, con_n)
        for m in MODES:
            con = np.concatenate([sims[m][k] for k in contrasts])
            boot[m].append(auc(sims[m]["paraphrase"][pi], con[ci]))
    print("\nPooled AUC with 95% bootstrap interval, and difference from raw:")
    for m in MODES:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        line = f"  {m:<15} {overall[m]:.2f} [{lo:.2f}, {hi:.2f}]"
        if m != "raw":
            d = np.asarray(boot[m]) - np.asarray(boot["raw"])
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            line += f"   difference {overall[m] - overall['raw']:+.2f} [{dlo:+.2f}, {dhi:+.2f}]"
        print(line)

    if explicit.fallbacks or restatement.fallbacks:
        print(f"\nWarning: {explicit.fallbacks + restatement.fallbacks} texts had no restatement "
              f"and were embedded raw.")

    if args.show:
        print("\nExample restatements:")
        for kind in KINDS:
            for (ta, ca), (tb, cb) in kinds[kind][: args.show]:
                for t, c in ((ta, ca), (tb, cb)):
                    r = restatement.prepare([t], [c])[0]
                    print(f"  [{kind}] {t!r}" + (f" | context: {c!r}" if c else "") + f"\n      -> {r!r}")

    if args.json:
        out = {
            "embedding_model": args.embedding_model,
            "restatement_model": llm.model_name(),
            "similarities": {m: {k: sims[m][k].round(4).tolist() for k in KINDS} for m in MODES},
            "auc_all": overall,
        }
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved {args.json}")


if __name__ == "__main__":
    main()
