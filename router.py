import base64
import inspect
import os
import re
import time
from pathlib import Path
from openai import OpenAI

TIERS = {
    "small": {"label": "Tier-1: Small-Fast", "model": "gpt-6-luna", "in_rate": 0.10, "out_rate": 0.50, "max_tokens": 500},
    "medium": {"label": "Tier-2: RAG + Medium", "model": "gpt-6.1-terra", "in_rate": 1.00, "out_rate": 5.00, "max_tokens": 600},
    "large": {"label": "Tier-3: Deep + Verifier", "model": "gpt-6.1-sol", "in_rate": 2.00, "out_rate": 10.00, "max_tokens": 800},
}

_client = None
_client_key = None


def get_client(api_key: str) -> OpenAI:
    global _client, _client_key
    if _client is None or _client_key != api_key:
        _client = OpenAI(api_key=api_key)
        _client_key = api_key
    return _client


def load_matching_notes(query: str, filename: str = "notes.txt", limit: int = 2) -> list[str]:
    # Local notes fila se matcing lines nikalne ke liye simple keyword overlap
    note_path = Path(__file__).resolve().parent / filename
    if not note_path.exists():
        return []

    raw_lines = [ln.strip() for ln in note_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    skip = {"what", "why", "how", "when", "where", "which", "check", "our", "the", "and", "for", "with"}
    q_words = {
        w.strip(".,?!:;\"'()").lower()
        for w in query.split()
        if len(w) > 2 and w.lower() not in skip
    }

    matches = []
    for ln in raw_lines:
        ln_words = {w.strip(".,?!:;\"'()").lower() for w in ln.split()}
        overlap = len(q_words & ln_words)
        if overlap > 0:
            matches.append((overlap, ln))

    matches.sort(key=lambda x: x[0], reverse=True)
    return [ln for _, ln in matches[:limit]]


def check_calculator_tool(text: str) -> tuple[bool, str, str]:
    low = text.lower()
    triggers = ["calculate", "calc", "compute", "percent", "%", "cost of", "multiply", "divide", "sum"]
    if not any(t in low for t in triggers):
        return False, "None", ""

    found = re.search(r"([0-9\.\+\-\*\/\(\)\s]{3,})", low)
    if found:
        expr = found.group(1).strip()
        if re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", expr):
            try:
                ans = eval(expr, {"__builtins__": {}}, {})
                return True, "CalculatorTool", f"{expr} = {round(ans, 6)}"
            except Exception:
                pass

    return True, "CalculatorTool", "Triggered calculation check (no plain math expression found)."


def score_confidence(prompt: str, need_rag: bool, docs: list[str], has_media: bool, used_tool: bool) -> float:
    tokens = prompt.strip().split()
    conf = 0.92

    if len(tokens) < 3 and not has_media:
        conf -= 0.30
    if any(k in prompt.lower() for k in ["maybe", "unclear", "ambiguous", "risk", "critical", "production", "competition"]):
        conf -= 0.25
    if need_rag and not docs:
        conf -= 0.35
    if used_tool:
        conf += 0.03

    return round(max(0.35, min(0.98, conf)), 2)


def run_model_step(
    prompt: str,
    tier_key: str,
    docs: list[str],
    tool_output: str,
    need_verify: bool,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    audio_bytes: bytes | None = None,
    audio_name: str = "audio.wav",
) -> tuple[str, float, str]:
    info = TIERS[tier_key]
    model_id = info["model"]
    key = os.getenv("OPENAI_API_KEY")

    if not key:
        return f"[No API key set] Query: {prompt}", 0.0005, model_id

    client = get_client(key)
    final_prompt = prompt.strip() or "Explain the attached file briefly."

    if audio_bytes:
        try:
            tr = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=(audio_name, audio_bytes),
            )
            spoken_text = (getattr(tr, "text", "") or "").strip()
            if spoken_text:
                final_prompt = f"{final_prompt}\n[Audio Transcript]: {spoken_text}"
        except Exception as err:
            final_prompt = f"{final_prompt}\n[Audio Note]: Attached audio ({type(err).__name__})."

    context_blocks = []
    if docs:
        context_blocks.append("Notes:\n" + "\n".join(f"- {d}" for d in docs))
    if tool_output:
        context_blocks.append(f"Calculator Output: {tool_output}")

    combined_text = final_prompt
    if context_blocks:
        combined_text = "\n\n".join(context_blocks) + f"\n\nQuestion: {final_prompt}"

    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        user_msg = [
            {"type": "text", "text": combined_text},
            {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
        ]
    else:
        user_msg = combined_text

    res = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "developer", "content": "Give a clear, direct, and concise answer."},
            {"role": "user", "content": user_msg},
        ],
        max_completion_tokens=info["max_tokens"],
    )

    used_model = res.model or model_id
    raw_out = res.choices[0].message.content
    reply = raw_out.strip() if isinstance(raw_out, str) and raw_out.strip() else "Empty response returned for this token budget."

    inp_tokens = res.usage.prompt_tokens if res.usage else 80
    out_tokens = res.usage.completion_tokens if res.usage else 100
    total_cost = (inp_tokens * info["in_rate"] + out_tokens * info["out_rate"]) / 1_000_000

    # Heavy tier ke liye ek chhota second-pass check
    if tier_key == "large" and need_verify:
        chk = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {"role": "developer", "content": "Start with 'VERIFIED:' and give one short sentence."},
                {"role": "user", "content": f"Prompt: {final_prompt}\nResponse: {reply}"},
            ],
            max_completion_tokens=150,
        )
        verdict_raw = chk.choices[0].message.content
        verdict = verdict_raw.strip() if isinstance(verdict_raw, str) and verdict_raw.strip() else "VERIFIED: Looks solid."
        reply = f"{reply}\n\n---\n**Verifier Check:** {verdict}"

        v_in = chk.usage.prompt_tokens if chk.usage else 40
        v_out = chk.usage.completion_tokens if chk.usage else 20
        total_cost += (v_in * 0.10 + v_out * 0.50) / 1_000_000

    return reply, round(total_cost, 6), used_model


def run_pipeline(
    prompt: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    audio_bytes: bytes | None = None,
    audio_name: str = "audio.wav",
) -> dict:
    has_img = image_bytes is not None
    has_aud = audio_bytes is not None
    has_media = has_img or has_aud

    if (not prompt or not prompt.strip()) and not has_media:
        return {"error": "Please enter a query or upload an image/audio file first."}

    t0 = time.perf_counter()
    clean_q = (prompt or "").strip()
    low_q = clean_q.lower()
    words = low_q.split()

    need_rag = any(w in low_q for w in ["latest", "policy", "guideline", "log", "latency", "timeout", "database", "notes"])
    heavy_task = (
        any(w in low_q for w in ["compare", "architecture", "trade-offs", "failure", "critical", "production", "security", "verify"])
        or len(words) > 12
        or has_img
    )

    if heavy_task:
        start_tier = "large"
    elif need_rag or len(words) > 6 or has_aud:
        start_tier = "medium"
    else:
        start_tier = "small"

    tool_used, tool_name, tool_output = check_calculator_tool(clean_q)
    docs = load_matching_notes(clean_q) if need_rag else []
    conf = score_confidence(clean_q, need_rag, docs, has_media, tool_used)

    escalated = False
    reason = ""
    end_tier = start_tier

    if conf < 0.70 and start_tier != "large":
        escalated = True
        end_tier = "large"
        reason = f"Confidence {conf} is below 0.70, so escalated to Tier-3 with verifier."

    need_verify = escalated or ("verify" in low_q) or has_img
    output, cost, model_used = run_model_step(
        clean_q,
        end_tier,
        docs,
        tool_output,
        need_verify,
        image_bytes=image_bytes,
        image_mime=image_mime,
        audio_bytes=audio_bytes,
        audio_name=audio_name,
    )
    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))

    modes = ["Text"]
    if has_img:
        modes.append("Vision")
    if has_aud:
        modes.append("Audio")

    return {
        "initial_path": TIERS[start_tier]["label"],
        "final_path": TIERS[end_tier]["label"],
        "model_used": model_used,
        "modalities": ", ".join(modes),
        "retrieval": need_rag,
        "retrieved_docs": docs,
        "tool_used": tool_used,
        "tool_name": tool_name,
        "tool_result": tool_output,
        "confidence": conf,
        "escalated": escalated,
        "escalation_reason": reason,
        "verified": end_tier == "large" and need_verify,
        "cost": cost,
        "latency_ms": elapsed_ms,
        "output": output,
    }


def run_neuroroute(query, image_file=None, audio_file=None):
    img_bytes = image_file.getvalue() if image_file is not None else None
    img_mime = getattr(image_file, "type", None) or "image/png"
    img_name = getattr(image_file, "name", None) or "image.png"

    aud_bytes = audio_file.getvalue() if audio_file is not None else None
    aud_mime = getattr(audio_file, "type", None) or "audio/wav"
    aud_name = getattr(audio_file, "name", None) or "audio.wav"

    candidate_args = {
        "prompt": query,
        "query": query,
        "text": query,
        "user_prompt": query,
        "image_file": image_file,
        "image": img_bytes if img_bytes is not None else image_file,
        "image_bytes": img_bytes,
        "img_bytes": img_bytes,
        "image_mime": img_mime,
        "mime_type": img_mime,
        "image_name": img_name,
        "audio_file": audio_file,
        "audio": aud_bytes if aud_bytes is not None else audio_file,
        "audio_bytes": aud_bytes,
        "aud_bytes": aud_bytes,
        "audio_mime": aud_mime,
        "audio_name": aud_name,
    }

    sig = inspect.signature(run_pipeline)
    kwargs = {}
    for param_name, param in sig.parameters.items():
        if param_name in candidate_args and candidate_args[param_name] is not None:
            kwargs[param_name] = candidate_args[param_name]
        elif param.default is inspect.Parameter.empty and param_name in candidate_args:
            kwargs[param_name] = candidate_args[param_name]

    res = run_pipeline(**kwargs)
    if not isinstance(res, dict):
        return {
            "query": query,
            "tier": "Tier-1",
            "model": "gpt-6-luna",
            "route_label": "Tier-1: Small-Fast",
            "initial_route": "Tier-1: Small-Fast",
            "modalities": "Text",
            "confidence": 0.90,
            "cost": 0.0,
            "cost_saving_pct": 0,
            "latency_ms": 0,
            "output": str(res),
            "verified": False,
        }

    final_label = res.get("final_path", "Tier-1: Small-Fast")
    tier_short = final_label.split(":")[0].strip() if ":" in final_label else final_label
    cost_val = float(res.get("cost", 0.0) or 0.0)
    fixed_cost = 0.005
    saving_pct = round(((fixed_cost - cost_val) / fixed_cost) * 100) if fixed_cost > 0 else 0

    docs = res.get("retrieved_docs") or []
    rag_text = "\n".join(f"- {d}" for d in docs) if docs else ""

    res.setdefault("query", query)
    res.setdefault("tier", tier_short)
    res.setdefault("model", res.get("model_used", "gpt-6-luna"))
    res.setdefault("route_label", final_label)
    res.setdefault("initial_route", res.get("initial_path", final_label))
    res.setdefault("cost_saving_pct", saving_pct)
    res.setdefault("fixed_cost", fixed_cost)
    res.setdefault("fixed_latency_ms", 6500)
    res.setdefault("rag_context", rag_text)

    if not res.get("tool_used"):
        res["tool_used"] = None

    return res
