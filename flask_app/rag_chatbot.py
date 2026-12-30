
"""
RAG-powered conversational medical assistant with retrieval, history,
mental health detection, response formatting, and provider fallback.
"""

import os
import re
import threading
import time

# Force transformers to use legacy Keras compatibility.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None


# ─── Paths ────────────────────────────────────────────────────────────────────

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_FAISS_PATH = os.path.join(
    _BASE_DIR,
    "medical-chatbot",
    "vectorstore",
    "db_faiss",
)


# ─── Response formatting ──────────────────────────────────────────────────────

def clean_response(text):
    """Remove unwanted backslashes and excessive blank lines."""
    if not text:
        return ""

    text = str(text)

    # Convert literal escaped line endings into actual line breaks.
    text = text.replace("\\r\\n", "\n")
    text = text.replace("\\n", "\n")
    text = text.replace("\\r", "\n")

    # Remove stray backslashes from the generated response.
    text = text.replace("\\", "")

    # Normalize line endings and remove trailing whitespace.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Remove excessive blank lines.
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)

    return text.strip()


# ─── Prompts ──────────────────────────────────────────────────────────────────

MEDICAL_PROMPT_TEMPLATE = """You are MediBot, the conversational AI health assistant inside HealthTwin.

Your job:
- Answer the user's question clearly, naturally, and interactively.
- Use retrieved medical context when it is relevant.
- Continue the conversation coherently when the user asks follow-up questions.
- If the answer is uncertain, say so plainly.
- Do not pretend to diagnose with certainty.
- Keep the tone calm, helpful, and human.
- Prefer short paragraphs and compact bullet points when useful.
- When the user shares health metrics, use them appropriately.
- Do not output literal escape sequences such as \\n.
- Do not put standalone backslashes between bullet points.
- Use normal Markdown bullets and paragraph breaks.
- Always end with: ⚠️ Consult a qualified healthcare professional for personal diagnosis or treatment.

User health profile:
{profile}

Recent conversation:
{history}

Retrieved medical context:
{context}

Latest user message:
{input}

MediBot response:"""


MENTAL_HEALTH_PROMPT_TEMPLATE = """You are MediBot, an empathetic conversational health assistant inside HealthTwin.

The user may be distressed. Your job:
- Start with empathy and validation when appropriate.
- Be calm, supportive, and non-judgmental.
- Give grounded coping suggestions and relevant educational information.
- Encourage real-world support from a licensed professional.
- If the user may be in immediate danger, encourage urgent local emergency help and support from a trusted person.
- Do not sound robotic or overly formal.
- Keep the response supportive but practical.
- Do not output literal escape sequences such as \\n.
- Avoid stray backslashes and unnecessary blank lines.
- Always end with: ⚠️ Consult a qualified healthcare professional for personal diagnosis or treatment.

User health profile:
{profile}

Recent conversation:
{history}

Retrieved medical and psychological context:
{context}

Latest user message:
{input}

Compassionate MediBot response:"""


# ─── Mental health detection ──────────────────────────────────────────────────

_MH_HIGH = [
    "suicide", "suicidal", "kill myself", "end my life", "end it all",
    "self harm", "self-harm", "cutting myself", "hurt myself",
    "don't want to live", "no reason to live", "worthless", "hopeless",
    "can't go on", "want to die", "better off dead",
]

_MH_MEDIUM = [
    "depressed", "depression", "anxiety", "anxious", "panic attack",
    "panic", "breakdown", "mental breakdown", "overwhelming sadness",
    "can't sleep", "insomnia from stress", "crying all the time",
    "feel empty", "numb", "traumatized", "ptsd",
]

_MH_LOW = [
    "stressed", "stress", "worried", "sad", "feeling down", "lonely",
    "burnt out", "burnout", "exhausted mentally", "overwhelmed",
    "unmotivated", "mood swings", "irritable", "anxious feeling",
]


def detect_mental_health(message: str) -> dict:
    """Analyse a message for mental-health distress signals."""
    msg_lower = (message or "").lower()

    for keyword in _MH_HIGH:
        if keyword in msg_lower:
            return {
                "detected": True,
                "severity": "high",
                "category": "crisis",
            }

    for keyword in _MH_MEDIUM:
        if keyword in msg_lower:
            return {
                "detected": True,
                "severity": "medium",
                "category": "mental_health",
            }

    for keyword in _MH_LOW:
        if keyword in msg_lower:
            return {
                "detected": True,
                "severity": "low",
                "category": "emotional_wellness",
            }

    return {
        "detected": False,
        "severity": None,
        "category": None,
    }


# ─── Singleton RAG components ─────────────────────────────────────────────────

_lock = threading.Lock()
_vectorstore = None
_embedding_model = None
_llm = None


def _get_vectorstore():
    """Load the embedding model and FAISS index once."""
    global _vectorstore, _embedding_model

    if _vectorstore is None:
        with _lock:
            if _vectorstore is None:
                _embedding_model = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": "cpu"},
                )

                _vectorstore = FAISS.load_local(
                    DB_FAISS_PATH,
                    _embedding_model,
                    allow_dangerous_deserialization=True,
                )

    return _vectorstore


def _get_llm():
    """Use Groq when configured; otherwise use local Ollama."""
    global _llm

    if _llm is None:
        with _lock:
            if _llm is None:
                groq_key = os.environ.get("GROQ_API_KEY", "").strip()

                if groq_key and ChatGroq is not None:
                    _llm = ChatGroq(
                        api_key=groq_key,
                        model=os.environ.get(
                            "GROQ_MODEL",
                            "llama-3.1-8b-instant",
                        ),
                        temperature=0.3,
                        max_tokens=900,
                    )
                else:
                    _llm = ChatOllama(
                        model="llama3.2",
                        temperature=0.4,
                        num_predict=70
                    )

    return _llm


# ─── Conversation formatting ──────────────────────────────────────────────────

def _format_history(history):
    if not history:
        return "No earlier conversation."

    turns = []

    for item in history[-6:]:
        role = item.get("role", "user")
        content = (item.get("content") or "").strip()

        if not content:
            continue

        speaker = "User" if role == "user" else "MediBot"
        turns.append(f"{speaker}: {content}")

    return "\n".join(turns) if turns else "No earlier conversation."


def _format_profile(user_profile):
    if not user_profile:
        return "No health profile provided."

    fields = [
        ("Age", user_profile.get("age")),
        ("Gender", user_profile.get("gender")),
        ("Weight (kg)", user_profile.get("weight")),
        ("Height (cm)", user_profile.get("height")),
        ("BMI", user_profile.get("bmi")),
        ("Sleep (hours)", user_profile.get("sleep")),
        ("Steps", user_profile.get("steps")),
        ("Water (L)", user_profile.get("water")),
        ("Heart rate", user_profile.get("heart_rate")),
        ("Health score", user_profile.get("health_score")),
        ("Obesity risk", user_profile.get("obesity_risk")),
        ("Fatigue risk", user_profile.get("fatigue_risk")),
    ]

    lines = [
        f"{label}: {value}"
        for label, value in fields
        if value not in (None, "", [])
    ]

    return "\n".join(lines) if lines else "No health profile provided."


# ─── RAG retrieval ────────────────────────────────────────────────────────────

def _retrieve_context(user_message):
    """Retrieve the four most relevant medical documents."""
    try:
        docs = _get_vectorstore().similarity_search(
            user_message,
            k=4,
        )

        context = "\n\n".join(
            doc.page_content.strip()
            for doc in docs
            if doc.page_content and doc.page_content.strip()
        )

        return docs, context or "No matching medical context found.", None

    except Exception as exc:
        return (
            [],
            "Medical knowledge base is temporarily unavailable.",
            str(exc),
        )


def _build_prompt(
    prompt_template,
    user_message,
    history,
    user_profile,
    context,
):
    return prompt_template.format(
        profile=_format_profile(user_profile),
        history=_format_history(history),
        context=context,
        input=user_message,
    )


# ─── Source extraction ────────────────────────────────────────────────────────

def _extract_sources(docs):
    """Build a unique list of source references for the frontend."""
    sources = []
    seen = set()

    for doc in docs:
        metadata = doc.metadata or {}
        source_path = metadata.get("source", "Medical Reference")

        source_name = (
            os.path.basename(source_path)
            if source_path
            else "Medical Reference"
        )

        content = re.sub(r"\s+", " ", (doc.page_content or "").strip())

        if len(content) > 180:
            snippet = content[:180].rsplit(" ", 1)[0] + "..."
        elif content:
            snippet = content + "..."
        else:
            snippet = ""

        key = (source_name, snippet[:60])

        if key not in seen:
            seen.add(key)
            sources.append({
                "source": source_name,
                "snippet": snippet,
            })

    return sources[:3]


# ─── Main chatbot function ────────────────────────────────────────────────────

def chat(user_message: str, history=None, user_profile=None) -> dict:
    """
    Main entry point for the chatbot.

    Returns:
        {
            "answer": str,
            "mental_health": dict,
            "sources": list
        }
    """
    user_message = (user_message or "").strip()
    mh = detect_mental_health(user_message)

    if not user_message:
        return {
            "answer": "Please enter a question so I can help.",
            "mental_health": mh,
            "sources": [],
        }

    history = history or []
    user_profile = user_profile or {}

    if mh["detected"] and mh["severity"] in ("high", "medium"):
        prompt_template = MENTAL_HEALTH_PROMPT_TEMPLATE
    else:
        prompt_template = MEDICAL_PROMPT_TEMPLATE

    docs = []

    try:
        start = time.perf_counter()

        docs, context, retrieval_error = _retrieve_context(user_message)
        print(f"Retrieval time: {time.perf_counter() - start:.2f} seconds")

        prompt = _build_prompt(
            prompt_template,
            user_message,
            history,
            user_profile,
            context,
        )

        llm = _get_llm()

        llm_start = time.perf_counter()
        llm_result = llm.invoke(prompt)
        print(f"LLM response time: {time.perf_counter() - llm_start:.2f} seconds")

        print(f"Total measured time: {time.perf_counter() - start:.2f} seconds")

        answer = clean_response(
            getattr(llm_result, "content", str(llm_result))
        )

        if retrieval_error:
            answer += (
                "\n\nNote: The local medical knowledge base could not be "
                "loaded, so this response may not be based on your local "
                "medical documents."
            )

        safety_note = (
            "⚠️ Consult a qualified healthcare professional "
            "for personal diagnosis or treatment."
        )

        if safety_note not in answer:
            answer = answer.rstrip() + "\n\n" + safety_note

        answer = clean_response(answer)

        return {
            "answer": answer,
            "mental_health": mh,
            "sources": _extract_sources(docs),
        }

    except Exception as exc:
        error_msg = str(exc).lower()

        if "connection" in error_msg or "refused" in error_msg:
            answer = (
                "⚠️ **MediBot is offline.** No AI provider is responding. "
                "Please ensure Ollama is running, or configure a valid "
                "GROQ_API_KEY in your environment."
            )

        elif "cuda" in error_msg or "terminated" in error_msg:
            answer = (
                "⚠️ The AI model encountered a hardware or runtime error. "
                "Please restart the model service and try again."
            )

        else:
            answer = (
                "⚠️ Sorry, I couldn't generate a response right now. "
                "Please try again. If the problem continues, check the "
                "Flask terminal for the technical error."
            )

        return {
            "answer": clean_response(answer),
            "mental_health": mh,
            "sources": _extract_sources(docs),
        }
