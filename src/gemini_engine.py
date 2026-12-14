"""
CurrencyGuard AI — Google Gemini Engine Integration
Provides advanced neural conversational intelligence, Multilingual & Tanglish code-mixing,
multimodal banknote scan context grounding, and BNS 2023 / RBI statutory compliance.
"""

import os
import re
import json
import logging
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

# Load local environment variables from .env
load_dotenv()

logger = logging.getLogger(__name__)

# Supported models in order of performance and availability
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-flash-latest",
    "gemini-1.5-flash"
]

class GeminiEngine:
    def __init__(self):
        self._api_key: Optional[str] = self._load_key()
        self._active_model: str = "gemini-3.5-flash-lite"
        self._client = None
        self._init_client()

    def _load_key(self) -> Optional[str]:
        """Loads API key from environment variables or .env."""
        key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
        return key.strip() if key else None

    def _init_client(self):
        """Initializes google-genai or langchain client if key is available."""
        if not self._api_key:
            self._client = None
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=self._api_key)
            logger.info("Initialized Google GenAI Client successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize google-genai Client: {e}")
            self._client = None

    def is_configured(self) -> bool:
        """Returns True if a valid Gemini API key is configured."""
        return bool(self._api_key and len(self._api_key) > 10)

    def get_status(self) -> Dict[str, Any]:
        """Returns current configuration and operational status."""
        configured = self.is_configured()
        masked_key = ""
        if configured:
            masked_key = f"{self._api_key[:4]}...{self._api_key[-4:]}"
        return {
            "configured": configured,
            "masked_key": masked_key,
            "active_model": self._active_model if configured else "Offline Rule Engine",
            "provider": "Google Gemini AI Studio",
            "supported_models": GEMINI_MODELS
        }

    def save_api_key(self, api_key: str, persist_to_file: bool = True) -> Dict[str, Any]:
        """
        Validates and saves the Gemini API key to runtime environment and .env file.
        """
        key = (api_key or "").strip()
        if not key:
            return {"success": False, "message": "API key cannot be empty."}

        # Test key validity before saving
        test_res = self.test_connection(key)
        if not test_res.get("success", False):
            return test_res

        self._api_key = key
        os.environ["GEMINI_API_KEY"] = key
        os.environ["GOOGLE_API_KEY"] = key
        self._init_client()

        if persist_to_file:
            try:
                base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                env_path = os.path.join(base_dir, ".env")
                lines = []
                key_written = False
                if os.path.exists(env_path):
                    with open(env_path, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    for idx, line in enumerate(lines):
                        if line.startswith("GEMINI_API_KEY=") or line.startswith("GOOGLE_API_KEY="):
                            lines[idx] = f"GEMINI_API_KEY={key}\n"
                            key_written = True
                            break
                if not key_written:
                    lines.append(f"GEMINI_API_KEY={key}\n")
                    lines.append(f"GOOGLE_API_KEY={key}\n")

                with open(env_path, "w", encoding="utf-8") as f:
                    f.writelines(lines)
            except Exception as e:
                logger.warning(f"Could not persist API key to .env file: {e}")

        return {
            "success": True,
            "message": "Gemini API key successfully verified and saved!",
            "active_model": self._active_model
        }

    def test_connection(self, key_to_test: Optional[str] = None) -> Dict[str, Any]:
        """
        Tests the connection to Google Gemini API with a minimal ping.
        """
        test_key = key_to_test or self._api_key
        if not test_key:
            return {"success": False, "message": "No API key configured to test."}

        # Try google.genai Client first
        try:
            from google import genai
            client = genai.Client(api_key=test_key)
            for model_name in GEMINI_MODELS:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents="Respond with the single word: OK"
                    )
                    if response and response.text:
                        self._active_model = model_name
                        return {
                            "success": True,
                            "message": f"Successfully connected to Google Gemini ({model_name})!",
                            "model": model_name
                        }
                except Exception:
                    continue
        except Exception:
            pass

        # Try langchain_google_genai
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            from langchain_core.messages import HumanMessage
            for model_name in GEMINI_MODELS:
                try:
                    llm = ChatGoogleGenerativeAI(
                        model=model_name,
                        google_api_key=test_key,
                        temperature=0.1
                    )
                    resp = llm.invoke([HumanMessage(content="Respond with: OK")])
                    if resp and resp.content:
                        self._active_model = model_name
                        return {
                            "success": True,
                            "message": f"Successfully connected via LangChain ({model_name})!",
                            "model": model_name
                        }
                except Exception:
                    continue
        except Exception:
            pass

        return {
            "success": False,
            "message": "Failed to connect to Gemini API. Please check if the key is valid and has quota."
        }

    def generate_response(
        self,
        message: str,
        context: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        lang: str = "auto"
    ) -> Optional[Dict[str, Any]]:
        """
        Generates a context-aware forensic response using Google Gemini API.
        Enforces BNS 2023, RBI 2025 Master Direction, and natural Tanglish/Tamil code-mixing.
        """
        if not self.is_configured():
            return None

        context = context or {}
        history = history or []
        query_text = (message or "").strip()
        lower = query_text.lower()

        # Language Detection
        if lang == "english":
            target_lang = "English"
            is_tamil_input = False
        elif lang == "tamil":
            target_lang = "Tamil (தமிழ்)"
            is_tamil_input = True
        else:
            is_tamil_input = any(w in lower for w in [
                "yaar", "yar", "kitta", "புகார்", "panrathu", "pannanum", "enga", "enna",
                "sollunga", "vantha", "vandha", "vanchu", "ezhudh", "ezhuthu",
                "kizhinja", "kilinja", "nanan", "nana", "poid", "otti", "bomma", "marri",
                "alavu", "chelladha", "kadai", "kalla", "epdi", "paadhi", "mudiyuma", "mudiyadhu",
                "koodu", "kudu", "solli", "kudra", "evlo", "edukkuma", "vechu", "panirru", "panni"
            ])
            target_lang = "Tanglish (Natural conversational Tamil in Latin script with English technical terms)" if is_tamil_input else "English"

        # Build Forensic Scan Context String if banknote data is attached
        scan_ctx_str = "No active banknote specimen currently in scanner session."
        if context:
            denom_info = context.get("denomination", {})
            denom_sym = denom_info.get("symbol", "INR") if isinstance(denom_info, dict) else str(denom_info)
            verdict = context.get("verdict", "PENDING_SCAN")
            score = context.get("composite_authenticity_score", context.get("composite_score", "N/A"))
            checks = context.get("security_checks", {})

            scan_ctx_str = (
                f"- Scanned Denomination: {denom_sym}\n"
                f"- Forensic Verdict: {verdict}\n"
                f"- Authenticity Score: {score}%\n"
            )
            if checks:
                scan_ctx_str += f"- Security Checks: {json.dumps(checks, indent=2)}\n"

        # Build System Instruction
        system_instruction = (
            "You are CurrencyGuard AI, an expert Senior Forensic Banknote Examiner and Indian Banking Legal Specialist.\n\n"
            "CRITICAL MANDATES & STATUTORY DIRECTIVES:\n"
            "1. Bharatiya Nyaya Sanhita (BNS) 2023 (Sections 178–182):\n"
            "   - Strictly reference BNS 2023 (which superseded IPC 1860 Sec 489A-E).\n"
            "   - Section 178: Counterfeiting currency notes (Life imprisonment or 10 yrs + fine).\n"
            "   - Section 179: Using as genuine, forged or counterfeit currency (10 yrs imprisonment).\n"
            "   - Section 180: Possession with intent to use as genuine (7 yrs imprisonment).\n"
            "   - Section 181: Making or possessing forging instruments/materials.\n"
            "   - Section 182: Making/using documents resembling currency (children bank notes, commercial mockups).\n"
            "   - Mens Rea Doctrine: An innocent person who unknowingly receives a fake note in normal trade is a Bona-fide Victim, NOT a criminal. Police CANNOT arrest them for innocently reporting or surrendering it.\n\n"
            "2. RBI Master Direction on Counterfeit Notes (2025 Edition):\n"
            "   - Mandatory Impounding: Bank must stamp 'COUNTERFEIT BANKNOTE IMPOUNDED' and issue an acknowledgment receipt (Form Annex-I).\n"
            "   - Zero Refund Rule: No credit or refund is given for counterfeit notes tendered.\n"
            "   - Police Reporting Threshold: Up to 4 notes in a transaction = Consolidated monthly report by Nodal Bank Officer. 5 or more notes = Immediate Police FIR.\n\n"
            "3. RBI Clean Note Policy & Note Refund Rules:\n"
            "   - Notes with pen writing or scribbling are 100% LEGAL TENDER. Banks must accept them.\n"
            "   - Torn Note Area Refund: Area >= 80% = Full cash refund (100%). Area 40% to 79% = Half cash refund (50%). Area < 40% = Zero refund.\n"
            "   - Washed/Wet Notes: Exchanged as 'Soiled Notes' under Clean Note Policy.\n\n"
            f"4. Language Directive: The user is communicating in {target_lang}.\n"
            "   - If Tanglish: Respond naturally in fluent Tanglish (conversational Tamil in English alphabet, e.g. 'Indha ₹500 note-la security thread missing-ah irundha...').\n"
            "   - If Tamil script: Respond in formal Tamil (தமிழ்).\n"
            "   - If English: Respond in banking-grade professional English.\n\n"
            "5. Tone & Structure:\n"
            "   - Direct, actionable, reassuring, and structured with bold highlights, bullet points, and statutory citations.\n"
            "   - Suggest 3 short relevant follow-up questions at the very end in a JSON block or bullet points."
        )

        # Build Conversation History String
        convo_prompt = f"ACTIVE BANKNOTE SCAN SESSION CONTEXT:\n{scan_ctx_str}\n\n"
        if history:
            convo_prompt += "RECENT CONVERSATION HISTORY:\n"
            for h in history[-5:]:
                role = "User" if h.get("role") == "user" else "Assistant"
                convo_prompt += f"{role}: {h.get('text', '')}\n"
            convo_prompt += "\n"

        convo_prompt += f"CURRENT USER MESSAGE:\n{query_text}"

        # Attempt Generation via Gemini
        generated_text = None
        used_model = self._active_model

        # Build Full Prompt with Direct System Prepending
        full_prompt = (
            f"### SYSTEM INSTRUCTION & STATUTORY BNS 2023 / RBI MANDATES:\n{system_instruction}\n\n"
            f"### CONVERSATION & ACTIVE SESSION:\n{convo_prompt}"
        )

        # 1. Attempt google.genai Client
        if self._client:
            for model_name in [self._active_model] + [m for m in GEMINI_MODELS if m != self._active_model]:
                try:
                    resp = self._client.models.generate_content(
                        model=model_name,
                        contents=full_prompt
                    )
                    if resp and resp.text:
                        generated_text = resp.text
                        used_model = model_name
                        self._active_model = model_name
                        break
                except Exception as e:
                    logger.debug(f"google.genai model {model_name} failed: {e}")
                    continue

        # 2. Attempt langchain_google_genai fallback
        if not generated_text:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                from langchain_core.messages import SystemMessage, HumanMessage
                for model_name in [self._active_model] + [m for m in GEMINI_MODELS if m != self._active_model]:
                    try:
                        llm = ChatGoogleGenerativeAI(
                            model=model_name,
                            google_api_key=self._api_key,
                            temperature=0.3
                        )
                        res = llm.invoke([
                            SystemMessage(content=system_instruction),
                            HumanMessage(content=convo_prompt)
                        ])
                        if res and res.content:
                            generated_text = res.content
                            used_model = model_name
                            self._active_model = model_name
                            break
                    except Exception as e:
                        logger.debug(f"LangChain Gemini model {model_name} failed: {e}")
                        continue
            except Exception:
                pass

        if not generated_text:
            return None

        # Parse follow-up suggested prompts
        suggested_prompts = self._extract_suggested_prompts(generated_text, is_tamil=is_tamil_input)

        badge_label = f"✨ Gemini ({used_model}) Grounded"
        if is_tamil_input:
            badge_label = f"✨ Gemini ({used_model}) தமிழ்"

        return {
            "reply": generated_text,
            "suggested_prompts": suggested_prompts,
            "badge": badge_label,
            "model": used_model,
            "is_gemini": True
        }

    def _extract_suggested_prompts(self, text: str, is_tamil: bool) -> List[str]:
        """Extracts or provides relevant follow-up prompts from text."""
        default_en = [
            "What is RBI Form Annex-I receipt?",
            "Will police arrest me for fake note?",
            "5-second shopkeeper counter test"
        ]
        default_ta = [
            "போலீஸ் என்னை கைது செய்யுமா?",
            "வங்கி Annex-I ரசீது என்றால் என்ன?",
            "5-நொடி கல்லாப்பெட்டி சோதனை"
        ]

        # Check if text contains suggested follow-ups
        lines = text.split("\n")
        extracted = []
        for line in lines[-10:]:
            line_s = line.strip().lstrip("*-•123456789. ")
            if line_s.endswith("?") and 10 < len(line_s) < 60:
                extracted.append(line_s)

        if len(extracted) >= 2:
            return extracted[:3]
        return default_ta if is_tamil else default_en


# Global Singleton
_gemini_engine = None

def get_gemini_engine() -> GeminiEngine:
    global _gemini_engine
    if _gemini_engine is None:
        _gemini_engine = GeminiEngine()
    return _gemini_engine
