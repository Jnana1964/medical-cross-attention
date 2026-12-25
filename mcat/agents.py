"""Three agents around the trained model, and the ReAct-style loop that runs them.

The model alone produces probabilities. Referral comes from fixed rules. A local language model,
if one is running, may only pick the next step from those allowed and phrase the summary.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from PIL import Image

from . import metrics
from .data import CANCER_IDX, CLASS_NAMES, CLASSES, MEL_IDX, Field, Schema
from .explain import clinical_factors, grad_cam

NOT_SAFE = "This tool can miss cancer. If the lesion is new, changing or worrying, see a doctor."


# ---------------------------------------------------------------- settings learned from validation data
@dataclass
class Policy:
    """Referral thresholds, set on validation patients and never on test patients."""

    cancer: float
    melanoma: float
    uncertainty: float
    max_questions: int = 3
    max_blank_share: float = 0.5  # with more of the form blank than this, a case is never cleared

    @classmethod
    def fit(cls, p: np.ndarray, uncertainty: np.ndarray, y: np.ndarray,
            cancer_sensitivity: float = 0.95, urgent_share: float = 0.05, uncertain_share: float = 0.15):
        """Cancer: the highest cut that still catches the wanted share of validation cancers.

        Melanoma: with about 7 melanomas in validation a sensitivity target would be noise, so the
        cut is a budget instead: the top share of lesions by melanoma probability is urgent.
        """
        cancer_p = p[:, CANCER_IDX].sum(1)
        return cls(
            cancer=float(np.quantile(cancer_p[np.isin(y, CANCER_IDX)], 1 - cancer_sensitivity, method="lower")),
            melanoma=float(np.quantile(p[:, MEL_IDX], 1 - urgent_share)),
            uncertainty=float(np.quantile(uncertainty, 1 - uncertain_share)),
        )


@dataclass
class AnswerModel:
    """How likely each answer is for each class, counted on training patients."""

    options: dict[str, list[float]]          # encoded values a field can take
    given_class: dict[str, list[list[float]]]  # class x option

    @classmethod
    def fit(cls, schema: Schema, x: np.ndarray, blank: np.ndarray, y: np.ndarray) -> "AnswerModel":
        options, given = {}, {}
        for j, f in enumerate(schema.fields):
            known = ~blank[:, j]
            values, labels = x[known, j], y[known]
            if f.numeric:  # five equally common ranges, each represented by its middle value
                edges = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
                code = np.digitize(values, edges)
                opts = [float(np.median(values[code == c])) for c in range(5)]
            else:
                code, opts = values.astype(int), [float(c) for c in range(len(f.choices))]
            table = np.ones((len(CLASSES), len(opts)))  # one pseudo-count per cell
            np.add.at(table, (labels, code), 1)
            options[f.name] = opts
            given[f.name] = (table / table.sum(1, keepdims=True)).tolist()
        return cls(options, given)


def expected_gain(predictor, answers: AnswerModel, tokens, x: np.ndarray, blank: np.ndarray) -> dict[str, float]:
    """Expected fall in entropy from learning each blank field, averaged over its likely answers."""
    fields = predictor.net.schema.fields
    holes = np.flatnonzero(blank[0])
    if not len(holes):
        return {}
    rows, spans = [(x[0], blank[0])], {}
    for j in holes:
        first = len(rows)
        for value in answers.options[fields[j].name]:
            xi, bi = x[0].copy(), blank[0].copy()
            xi[j], bi[j] = value, False
            rows.append((xi, bi))
        spans[j] = slice(first, len(rows))
    p = predictor.predict(tokens, np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]))["probs"]
    h = metrics.entropy(p)
    gains = {}
    for j, span in spans.items():
        likely = p[0] @ np.array(answers.given_class[fields[j].name])
        gains[fields[j].name] = float(h[0] - likely @ h[span])
    return gains


# ---------------------------------------------------------------- a case and its log
@dataclass
class Case:
    photo: Image.Image
    answers: dict[str, object]
    tokens: torch.Tensor | None = None
    photo_problem: str | None = None
    prediction: dict | None = None
    asked: list[str] = field(default_factory=list)
    question: Field | None = None
    checks: dict | None = None
    referral: dict | None = None
    explanation: dict | None = None
    log: list[dict] = field(default_factory=list)


def photo_problem(photo: Image.Image) -> str | None:
    """Catch photos the model should not be trusted with. Limits are deliberately loose."""
    if min(photo.size) < 100:
        return "The photo is too small. Move closer and take it again."
    grey = photo.convert("L")
    grey.thumbnail((512, 512))
    g = np.asarray(grey, np.float32)
    if g.mean() < 35:
        return "The photo is too dark. Take it again in better light."
    if g.mean() > 235:
        return "The photo is overexposed. Take it again without flash or direct sun."
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    if lap.std() < 2:
        return "The photo is blurred. Hold the phone still and take it again."
    return None


# ---------------------------------------------------------------- the agents
class DataQualityAgent:
    def __init__(self, predictor, answers: AnswerModel, policy: Policy):
        self.predictor, self.answers, self.policy = predictor, answers, policy

    def check_photo(self, case: Case) -> str:
        case.photo_problem = photo_problem(case.photo) or ""
        return case.photo_problem or "The photo is usable."

    def can_ask(self, case: Case) -> bool:
        """Ask when the model is uncertain, and also before letting a case go without a referral."""
        blanks = [f.name for f in self.predictor.net.schema.fields if case.answers.get(f.name) is None]
        uncertain = case.prediction["uncertainty"] > self.policy.uncertainty
        clearing = decide_referral(
            np.array(case.prediction["probs"]), False, False, False, self.policy)["level"] == "none"
        return (
            (uncertain or clearing)
            and len(case.asked) < self.policy.max_questions
            and any(name not in case.asked for name in blanks)
        )

    def ask(self, case: Case) -> str:
        x, blank = self.predictor.net.schema.encode([case.answers])
        gains = expected_gain(self.predictor, self.answers, case.tokens, x, blank)
        gains = {k: v for k, v in gains.items() if k not in case.asked}
        best = max(gains, key=gains.get)
        case.question = next(f for f in self.predictor.net.schema.fields if f.name == best)
        case.asked.append(best)
        ranked = ", ".join(f"{k} {v:.3f}" for k, v in sorted(gains.items(), key=lambda kv: -kv[1]))
        return f"Asking about {best}. Expected fall in uncertainty: {ranked}."


class VerificationAgent:
    def __init__(self, policy: Policy):
        self.policy = policy

    def verify(self, case: Case) -> str:
        p = case.prediction
        photo, form = np.array(p["photo_only"]), np.array(p["form_only"])
        sides = [bool(q[CANCER_IDX].sum() > 0.5) for q in (photo, form)]
        # With no answers at all there is nothing for the photo to disagree with.
        has_form = any(v is not None for v in case.answers.values())
        case.checks = {
            "uncertain": p["uncertainty"] > self.policy.uncertainty,
            "conflict": has_form and sides[0] != sides[1],
            "photo_only_cancer": float(photo[CANCER_IDX].sum()),
            "form_only_cancer": float(form[CANCER_IDX].sum()),
        }
        return (f"Uncertainty {p['uncertainty']:.2f} (limit {self.policy.uncertainty:.2f}). Cancer probability "
                f"{case.checks['photo_only_cancer']:.2f} from the photo alone and "
                f"{case.checks['form_only_cancer']:.2f} from the form alone.")


def decide_referral(
    probs: np.ndarray, uncertain: bool, conflict: bool, bad_photo: bool, policy: Policy, blank_share: float = 0.0,
) -> dict:
    """The referral rules. Plain code, so the same case always gets the same decision."""
    cancer = float(probs[CANCER_IDX].sum())
    if probs[MEL_IDX] >= policy.melanoma:
        return {"level": "urgent", "reasons": [f"melanoma probability {probs[MEL_IDX]:.0%} passes its limit of {policy.melanoma:.0%}"]}
    reasons = []
    if cancer >= policy.cancer:
        reasons.append(f"cancer probability {cancer:.0%} passes its limit of {policy.cancer:.0%}")
    if uncertain:
        reasons.append("the model is too uncertain to rely on")
    if conflict:
        reasons.append("the photo and the clinical answers point in different directions")
    if bad_photo:
        reasons.append("the photo is not good enough")
    if blank_share > policy.max_blank_share:
        reasons.append("too few clinical answers were given to clear this lesion")
    return {"level": "refer" if reasons else "none", "reasons": reasons}


class ExplanationReferralAgent:
    def __init__(self, predictor, policy: Policy):
        self.predictor, self.policy = predictor, policy

    def refer(self, case: Case) -> str:
        fields = self.predictor.net.schema.fields
        blank_share = sum(case.answers.get(f.name) is None for f in fields) / len(fields)
        case.referral = decide_referral(
            np.array(case.prediction["probs"]), case.checks["uncertain"], case.checks["conflict"],
            bool(case.photo_problem), self.policy, blank_share)
        return f"Referral level: {case.referral['level']}. " + "; ".join(case.referral["reasons"])

    def explain(self, case: Case) -> str:
        x, blank = self.predictor.net.schema.encode([case.answers])
        target = CLASSES.index(case.prediction["class"])
        case.explanation = {
            "heatmap": grad_cam(self.predictor, case.tokens, x, blank, target),
            "factors": clinical_factors(self.predictor, case.tokens, x, blank, target),
            "summary": self.summary(case),
        }
        return "Heatmap and clinical factors are ready."

    @staticmethod
    def summary(case: Case) -> str:
        p, r = case.prediction, case.referral
        advice = {
            "urgent": "Refer to a dermatologist urgently",
            "refer": "Refer to a dermatologist",
            "none": "No referral rule was triggered",
        }[r["level"]]
        why = f" because {', and '.join(r['reasons'])}" if r["reasons"] else ""
        return (f"Most likely class: {CLASS_NAMES[p['class']]} ({p['confidence']:.0%}). {advice}{why}. "
                + ("" if r["level"] != "none" else NOT_SAFE)).strip()


# ---------------------------------------------------------------- planners
class RulePlanner:
    """Takes the first allowed step: ask while a question can help, then verify, refer, explain."""

    def choose(self, case: Case, allowed: list[str]) -> tuple[str, str]:
        return allowed[0], "fixed order"

    def phrase(self, summary: str) -> str:
        return summary


class LocalModelPlanner(RulePlanner):
    """Uses a language model served by Ollama on this computer. Any fault falls back to the rules."""

    def __init__(self, model: str = "llama3.2:3b", url: str = "http://127.0.0.1:11434", timeout: float = 30):
        self.model, self.url, self.timeout = model, url, timeout

    def _call(self, prompt: str) -> dict:
        import httpx

        r = httpx.post(f"{self.url}/api/generate", timeout=self.timeout, json={
            "model": self.model, "prompt": prompt, "stream": False, "format": "json",
            "options": {"temperature": 0}})
        r.raise_for_status()
        return json.loads(r.json()["response"])

    def choose(self, case, allowed):
        if len(allowed) == 1:
            return allowed[0], "only step allowed"
        state = {k: case.prediction[k] for k in ("class", "confidence", "uncertainty")} if case.prediction else {}
        prompt = (
            "You coordinate a skin lesion screening workflow. You never diagnose.\n"
            f"State: {json.dumps(state)}. Questions asked so far: {case.asked}.\n"
            f"Last observations: {[e['observation'] for e in case.log[-3:]]}\n"
            f"Choose the next step from {allowed}. Asking helps when the model is uncertain.\n"
            'Reply as JSON: {"thought": "<one sentence>", "action": "<step>"}')
        try:
            reply = self._call(prompt)
            if reply["action"] in allowed:
                return reply["action"], str(reply.get("thought", ""))[:300]
            reason = f"language model chose a step that is not allowed ({str(reply['action'])[:40]!r})"
        except Exception as e:  # the workflow must finish whatever the language model does
            reason = f"language model unavailable ({type(e).__name__})"
        return allowed[0], f"{reason}; used the fixed order"

    def phrase(self, summary):
        """Reword the summary, but keep the original if any number, class or key word went missing."""
        prompt = ("Rewrite this for a health worker in two or three plain sentences. Keep every number, every "
                  'class name and the referral advice. Add nothing. Reply as JSON: {"text": "..."}\n' + summary)
        try:
            text = str(self._call(prompt)["text"])
        except Exception:
            return summary
        return text if same_facts(summary, text) else summary


def same_facts(original: str, reworded: str) -> bool:
    """True if the rewording has the same numbers and classes, and the same referral advice."""
    import re

    def facts(s):
        low = s.lower()
        return (sorted(re.findall(r"\d+(?:\.\d+)?", s)), {c for c in CLASS_NAMES.values() if c.lower() in low},
                "urgent" in low, "no referral" in low, "miss cancer" in low)

    risky = re.search(r"\b(safe|benign|harmless|nothing to worry|not cancer|no cancer)\b", reworded.lower())
    return facts(original) == facts(reworded) and not risky


# ---------------------------------------------------------------- the loop
class Orchestrator:
    """Think, act, observe, repeat. `run` stops early when it needs an answer from the health worker."""

    def __init__(self, predictor, policy: Policy, answers: AnswerModel, planner: RulePlanner | None = None,
                 mc_passes: int = 20):
        self.predictor, self.planner, self.mc_passes = predictor, planner or RulePlanner(), mc_passes
        self.policy = policy
        self.quality = DataQualityAgent(predictor, answers, policy)
        self.verifier = VerificationAgent(policy)
        self.referrer = ExplanationReferralAgent(predictor, policy)

    def allowed(self, case: Case) -> list[str]:
        if case.photo_problem is None:
            return ["check_photo"]
        if case.prediction is None:
            return ["predict"]
        if case.checks is None:
            if not self.quality.can_ask(case):
                return ["verify"]
            # An uncertain case is referred whether or not more is asked, so stopping early is harmless.
            # A case about to be cleared must be asked about first.
            uncertain = case.prediction["uncertainty"] > self.policy.uncertainty
            return ["ask_question", "verify"] if uncertain else ["ask_question"]
        if case.referral is None:
            return ["refer"]
        return ["explain"] if case.explanation is None else []

    def predict(self, case: Case) -> str:
        from .models import eval_transform

        if case.tokens is None:
            case.tokens = self.predictor.encode(eval_transform(case.photo).unsqueeze(0))
        x, blank = self.predictor.net.schema.encode([case.answers])
        torch.manual_seed(0)  # the same case must always give the same numbers
        r = self.predictor.predict(case.tokens, x, blank, self.mc_passes)
        p = r["mc_probs"][0]
        case.prediction = {
            "class": CLASSES[int(p.argmax())], "confidence": float(p.max()), "probs": p.tolist(),
            "uncertainty": float(r["entropy"][0]), "photo_only": r["image_probs"][0].tolist(),
            "form_only": r["clinical_probs"][0].tolist(),
        }
        return f"{case.prediction['class']} at {p.max():.0%}, uncertainty {r['entropy'][0]:.2f}."

    def run(self, case: Case) -> Case:
        actions = {
            "check_photo": self.quality.check_photo, "predict": self.predict,
            "ask_question": self.quality.ask, "verify": self.verifier.verify,
            "refer": self.referrer.refer, "explain": self.referrer.explain,
        }
        while case.question is None and (allowed := self.allowed(case)):
            action, thought = self.planner.choose(case, allowed)
            case.log.append({"thought": thought, "action": action, "observation": actions[action](case)})
        if case.explanation and "text" not in case.explanation:
            case.explanation["text"] = self.planner.phrase(case.explanation["summary"])
        return case

    def answer(self, case: Case, value) -> Case:
        """Record the reply to the open question (None means "don't know") and continue."""
        name = case.question.name
        case.question = None
        case.answers[name] = value
        case.log.append({"thought": "", "action": "answer", "observation": f"{name}: {value if value is not None else 'not known'}"})
        if value is not None:
            case.prediction = None
        return self.run(case)


def save_setup(path, policy: Policy, answers: AnswerModel) -> None:
    path.write_text(json.dumps({"policy": asdict(policy), "answers": asdict(answers)}, indent=1))


def load_setup(path) -> tuple[Policy, AnswerModel]:
    d = json.loads(path.read_text())
    return Policy(**d["policy"]), AnswerModel(**d["answers"])
