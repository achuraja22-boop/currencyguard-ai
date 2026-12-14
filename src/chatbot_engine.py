"""
CurrencyGuard AI Chatbot Engine — Fully Bilingual Real-Time Problem Solver
Natively supports both:
1. 🇬🇧 English (Professional banking-grade forensic advice)
2. 🇮🇳 Tamil & Tanglish (Natural conversational Tamil transliterated/scripted)

Solves everyday real-world currency problems:
1. 🧮 Interactive Live Torn Note Refund Calculator (Exact ₹ calculation)
2. 🖊️ Pen Marks & Number Writing (RBI Clean Note Policy & Legal Tender Rule)
3. 🌊 Washed in Washing Machine / Wet / Faded Notes (Soiled Note Replacement)
4. 🩹 Cello-Tape & Joined Notes (2-piece matching serial number rule)
5. 🤡 Toy Money / Children Bank of India / Churan Note Scams
6. 🪡 Peeling / Glued Foil Security Thread (Counterfeit sticker detection)
7. 🏛️ Bank Cashier Refusal & RBI Banking Ombudsman Escalation
8. 🪪 Duplicate Serial Numbers & Star (*) Series Detection
9. 🪙 Burnt / Acid / Charred Note Adjudication
10. 🏷️ Old Demonetized ₹500/₹1000 Note Status
11. 🔍 Live Photo Quality & Diagnostic Failure Troubleshooting
12. 🏪 5-Second Shopkeeper Counter Test (Collar Scratch, 45° Tilt, Light Flip)
13. 🏧 ATM Counterfeit Note Incident Protocol (CCTV Proof & Annex-III)
14. 🏦 CDM Machine Rejections Fixes
15. ⚖️ BNS 2023 Sections 178-182 Legal Protection & Mens Rea Shield
16. 🚨 Official Complaint Authority Directory (Bank, Police FIR, Cyber Crime 1930)
"""

import re
import datetime
from src.currency_spec import INR_DENOMINATIONS
from src.rag_engine import get_rag_engine
from src.gemini_engine import get_gemini_engine

class CurrencyChatbotEngine:
    def __init__(self):
        self.rag_engine = get_rag_engine()
        self.gemini_engine = get_gemini_engine()
        self.welcome_message_en = (
            "Welcome! I am **CurrencyGuard AI Real-Time Assistant**, your 24/7 Indian Currency & RBI guide.\n\n"
            "**Real-World Problems I Can Solve For You Instantly:**\n"
            "* 🖊️ **Pen Marks & Writing:** Is a note with scribbling or mobile numbers legal tender? Can banks refuse it?\n"
            "* 🌊 **Washed / Wet Note:** How to exchange a note accidentally washed in a washing machine?\n"
            "* 🩹 **Cello-Taped Note:** Can a note torn into two pieces and taped be exchanged for 100% value?\n"
            "* 🧮 **Torn Note ₹ Calculator:** Tell me the remaining area (e.g. *'500 note 60% remaining'*), I will calculate your cash refund!\n"
            "* 🤡 **Children Bank Note:** Received a 'Full of Fun' or 'Children Bank' toy note in change? What to do?\n"
            "* 🏛️ **Bank Cashier Refusal:** How to file an RBI Ombudsman complaint if a bank cashier refuses exchange?\n"
            "* 🪪 **Duplicate Serial Number:** What does it mean if two notes share the same number? What is a Star (*) note?\n"
            "* 🏪 **5-Second Counter Test:** How to verify a note in 5 seconds at the counter without a machine?\n"
            "* 🏧 **ATM Fake Note Incident:** How to get a 100% refund from the bank using CCTV proof?\n"
            "* 🚨 **Complaint Authority:** Who to complain to if you receive a fake note? (Bank, Police FIR, Cyber Crime 1930)\n\n"
            "*Click any button above or type your question in English or Tanglish!*"
        )
        self.welcome_message_ta = (
            "வணக்கம்! I am **CurrencyGuard AI Real-Time Problem Solver**, உங்கள் 24/7 இந்திய கரன்சி & வங்கி வழிகாட்டி.\n\n"
            "**நான் உடனுக்குடன் தீர்க்கும் 10 நடைமுறை பிரச்சனைகள்:**\n"
            "* 🖊️ **பேனா கிறுக்கல் / எண்கள்:** நோட்டில் பேனா எழுதியிருந்தால் செல்லுமா? வங்கி ஏற்குமா?\n"
            "* 🌊 **நனைந்த / துவைக்கப்பட்ட நோட்டு:** வாஷிங் மெஷினில் துவைக்கப்பட்ட நோட்டை மாற்றுவது எப்படி?\n"
            "* 🩹 **செலோடேப் ஒட்டிய நோட்டு:** இரண்டாக கிழிந்து டேப் ஒட்டிய நோட்டுக்கு முழு பணம் கிடைக்குமா?\n"
            "* 🧮 **கிழிந்த நோட்டு ரீபண்ட் கணக்கீடு:** பரப்பளவு சொல்லுங்கள் (எ.கா: *'500 note 60%'*), ரீபண்ட் தொகையை உடனே கணக்கிடுவேன்!\n"
            "* 🤡 **Children Bank பொம்மை பணம்:** சில்லறையில் 'Full of Fun' பொம்மை நோட்டு வந்தால் என்ன செய்வது?\n"
            "* 🏛️ **வங்கி மாற்ற மறுத்தால்:** வங்கி கேஷியர் மறுத்தால் RBI Ombudsman புகார் அளிப்பது எப்படி?\n"
            "* 🪪 **ஒரே சீரியல் நம்பரில் 2 நோட்டு:** இரண்டும் போலியா? ஸ்டார் (*) மாற்று நோட்டு என்றால் என்ன?\n"
            "* 🏪 **5-நொடி கல்லாப்பெட்டி சோதனை:** மெஷின் இல்லாமல் 5 நொடியில் போலி நோட்டை அறிவது எப்படி?\n"
            "* 🏧 **ATM போலி நோட்டு:** ATM-ல் கள்ள நோட்டு வந்தால் CCTV கேமரா மூலம் 100% ரீபண்ட் பெறுவது எப்படி?\n"
            "* 🚨 **யாரிடம் புகார் செய்வது?:** போலி நோட்டு வந்தால் காவல் துறை & வங்கியில் புகார் அளிக்கும் முறை.\n\n"
            "*மேலே உள்ள பட்டன்களை கிளிக் செய்யுங்கள் அல்லது தமிழில் தட்டச்சு செய்யுங்கள்!*"
        )
        self.welcome_message = self.welcome_message_ta

        self.suggested_starter_prompts_en = [
            "🚨 Whom to complain if fake note received?",
            "🖊️ Is pen written note legal tender?",
            "🌊 Note washed in washing machine exchange",
            "🩹 Can I exchange cello taped note in bank?",
            "🧮 500 note 60% area refund calculator",
            "🤡 Received children bank toy note what to do?",
            "🏪 5-Second Shopkeeper Counter Test",
            "🏧 ATM gave fake note - What to do?",
            "🏛️ Bank cashier refused to exchange soiled note",
            "🚨 Will police arrest me for fake note?"
        ]
        self.suggested_starter_prompts_ta = [
            "🚨 போலி நோட்டு புகார்: யாரிடம் புகார் செய்வது?",
            "🖊️ Notela pen ezhudhirukku, selluma?",
            "🌊 Washing machine-la nananjiruchu",
            "🩹 Tape ottina note bank edukkuma?",
            "🧮 500 note 60% irukku refund evlo?",
            "🤡 Children bank note vandhuduchu",
            "🏪 5-Second Shopkeeper Counter Test",
            "🏧 ATM gave fake note - What to do?",
            "🏛️ Bank cashier refuse panna enna pannanum?",
            "🚨 Will police arrest me for fake note?"
        ]
        self.suggested_starter_prompts = self.suggested_starter_prompts_ta

    def get_welcome_message(self, is_tamil: bool = True) -> str:
        return self.welcome_message_ta if is_tamil else self.welcome_message_en

    def get_suggested_prompts(self, is_tamil: bool = True) -> list:
        return self.suggested_starter_prompts_ta if is_tamil else self.suggested_starter_prompts_en

    def respond(self, message: str, context: dict = None, history: list = None, lang: str = "auto") -> dict:
        text = (message or "").strip()
        lower = text.lower()
        now_time = datetime.datetime.now().strftime("%I:%M %p")

        context = context or {}
        history = history or []

        # Determine Language Directive
        if lang == "english":
            is_ta = False
        elif lang == "tamil":
            is_ta = True
        else:
            is_ta = any(w in lower for w in [
                "yaar", "yar", "kitta", "புகார்", "panrathu", "pannanum", "enga", "enna",
                "sollunga", "vantha", "vandha", "vanchu", "vanthuchu", "ezhudh", "ezhuthu",
                "kizhinja", "kilinja", "nanan", "nana", "poid", "otti", "bomma", "marri",
                "alavu", "chelladha", "kadai", "kalla", "epdi", "paadhi", "mudiyuma", "mudiyadhu",
                "koodu", "kudu", "solli", "kudra", "evlo", "edukkuma", "vechu", "panirru", "paniru",
                "neeye", "nee ye", "panniru", "pannu", "kudunga", "thanga", "solra", "solla"
            ])


        # ---------------------------------------------------------------------
        # 0A. Auto-detect pasted Gemini API Key (e.g. AIzaSy...)
        # ---------------------------------------------------------------------
        key_match = re.search(r'AIzaSy[A-Za-z0-9_-]{33}', text)
        if key_match:
            pasted_key = key_match.group(0)
            save_res = self.gemini_engine.save_api_key(pasted_key)
            if save_res.get("success"):
                reply = (
                    "### ✨ Google Gemini API Key Successfully Activated!\n\n"
                    "உங்க Gemini API Key தானாகவே detect செய்யப்பட்டு `.env` கோப்பில் சேமிக்கப்பட்டது.\n"
                    f"- **Active Model**: {save_res.get('active_model', 'gemini-1.5-flash')}\n"
                    "- **Status**: 🟢 Online & Grounded\n\n"
                    "இப்போது நீங்கள் எந்த கேள்வியையும் English, தமிழ், அல்லது Tanglish-ல் கேட்கலாம்!"
                    if is_ta else
                    "### ✨ Google Gemini API Key Successfully Activated!\n\n"
                    "Your Gemini API Key was automatically detected and saved into `.env`.\n"
                    f"- **Active Model**: {save_res.get('active_model', 'gemini-1.5-flash')}\n"
                    "- **Status**: 🟢 Online & Grounded\n\n"
                    "You can now ask any question in English, Tamil, or Tanglish!"
                )
                return {
                    "reply": reply,
                    "suggested_prompts": self.get_suggested_prompts(is_tamil=is_ta)[:3],
                    "badge": "🟢 Gemini Activated",
                    "timestamp": now_time
                }

        # ---------------------------------------------------------------------
        # 0B. User asking to setup Gemini or asking about Gemini Key
        # ---------------------------------------------------------------------
        if any(w in lower for w in [
            "nee ye paniru", "neeye paniru", "neeye panniru", "neeye pannu", "nee ye pannu",
            "gemini key", "gemini setup", "gemini activate", "api key enga", "key illai",
            "key illa", "gemini eppadi", "how to setup gemini", "gemini upgrade"
        ]):
            if is_ta:
                reply = (
                    "### 🤖 Google Gemini AI Setup வழிகாட்டி:\n\n"
                    "Google Gemini API Key என்பது உங்கள் Google AI Studio கணக்கின் தனிப்பட்ட பாதுகாப்புக் குறியீடு (Private API Key). "
                    "பாதுகாப்பு விதிகளின்படி அதை உங்கள் அனுமதி மற்றும் Google கணக்கு இல்லாமல் நேரடியாக தானாக உருவாக்க முடியாது.\n\n"
                    "**ஆனால் நீங்கள் எளிதாக activate செய்யலாம்:**\n"
                    "1. உங்களிடம் ஏற்கனவே Gemini API Key இருந்தால், அதை **இங்கேயே சாட்டில் பேஸ்ட் செய்யுங்கள்** (e.g., `AIzaSy...`). நான் உடனே detect செய்து `.env`-ல் சேமித்து activate செய்துவிடுவேன்!\n"
                    "2. அல்லது புதிய இலவச Key பெற: [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) தளத்தில் **'Get API Key'** கிளிக் செய்து இலவசமாகப் பெறலாம்.\n\n"
                    "💡 **குறிப்பு**: Key இல்லாமலேயே உங்கள் CurrencyGuard Assistant 100% தயாராக இயங்குகிறது! "
                    "கள்ள நோட்டுச் சட்டம் (BNS 2023), RBI விதிமுறைகள், கிழிந்த நோட்டு கணக்கீடு, மற்றும் பேனா கிறுக்கல் நோட்டுகள் பற்றி தாராளமாகக் கேட்கலாம்."
                )
            else:
                reply = (
                    "### 🤖 Google Gemini AI Setup Guide:\n\n"
                    "A Google Gemini API Key is a private credential tied to your personal Google AI Studio account. "
                    "By security policy, it cannot be automatically generated without your Google account login.\n\n"
                    "**Easy Ways to Activate:**\n"
                    "1. If you have a key, simply **paste it directly into this chat** (e.g., `AIzaSy...`)! The engine will auto-detect and save it to `.env`.\n"
                    "2. To get a free key in 30 seconds: Visit [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) and click **'Get API Key'**.\n\n"
                    "💡 **Note**: Even without an API key, CurrencyGuard AI is 100% active and equipped to answer all currency problems, BNS 2023 criminal statutes, RBI refund rules, and retail counter verification protocols!"
                )
            return {
                "reply": reply,
                "suggested_prompts": self.get_suggested_prompts(is_tamil=is_ta)[:3],
                "badge": f"🤖 Gemini Guide ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 1. Complaint Authority: Who to complain if fake note received?
        # ---------------------------------------------------------------------
        is_complaint_query = any(w in lower for w in [
            "complaint", "புகார்", "yaar kitta", "who to report", "whom to report",
            "whom to complain", "who to complain", "police complaint", "report fake note",
            "yar kitta", "yaaridam", "who to contact", "authority", "where to complain",
            "fake note complain", "complain panrathu", "complaint pannanum", "who should i complain",
            "yaar kitta complaint", "fake note vanchunaa"
        ])
        if is_complaint_query:
            return {
                "reply": self._handle_complaint_authorities(is_tamil=is_ta),
                "suggested_prompts": [
                    "Will police arrest me for fake note?",
                    "What is RBI Form Annex-I?",
                    "ATM fake note procedure"
                ] if not is_ta else [
                    "போலீஸ் என்னை கைது செய்யுமா?",
                    "வங்கி Annex-I ரசீது என்றால் என்ன?",
                    "ATM போலி நோட்டு புகார்"
                ],
                "badge": f"🚨 Official Complaint Authority ({'தமிழ்' if is_ta else 'EN'})" if not is_ta else "🚨 புகார் அதிகார அமைப்பு வழிகாட்டி",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 1. Interactive Torn Note Refund Calculator (e.g. "500 note 60%", "75% kizhinjirukku")
        # ---------------------------------------------------------------------
        has_percentage = bool(re.search(r'\d{1,3}\s*%', lower))
        has_torn_words = any(w in lower for w in ["torn", "kizhinja", "kilinja", "damaged", "damage", "area", "percent", "paadhi", "half", "refund", "evlo"])
        is_score_query = any(w in lower for w in ["score", "harudhu", "varudhu", "varuthu", "upload pana", "accuracy"])
        if ((has_percentage and has_torn_words) or ("calculate" in lower and has_torn_words) or ("refund evlo" in lower)) and not is_score_query:
            return {
                "reply": self._handle_interactive_torn_calc(text, lower, is_tamil=is_ta),
                "suggested_prompts": [
                    "Can bank refuse torn note exchange?",
                    "Do I need a bank account for exchange?",
                    "5-second counter test"
                ] if not is_ta else [
                    "வங்கி மாற்ற மறுத்தால் என்ன செய்வது?",
                    "மாற்ற வங்கி கணக்கு தேவையா?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"🧮 Live Torn Note Calculator ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 2. Pen Marks / Scribbling / Mobile Numbers (Very common real-time problem)
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["pen", "ink", "scribbl", "ezhudh", "ezhuthu", "number pottu", "stamp mark", "writing on note", "writing"]):
            return {
                "reply": self._handle_pen_marks(is_tamil=is_ta),
                "suggested_prompts": [
                    "Washed in washing machine note rules",
                    "Tape joined note exchange",
                    "Bank cashier refusing exchange"
                ] if not is_ta else [
                    "துவைக்கப்பட்ட நோட்டை மாற்றுவது எப்படி?",
                    "டேப் ஒட்டிய நோட்டு வங்கி ஏற்குமா?",
                    "வங்கி கேஷியர் மாற்ற மறுத்தால்?"
                ],
                "badge": f"🖊️ Pen & Writing Legal Tender ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 3. Washed in Washing Machine / Wet Note / Color Faded
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["wash", "washing machine", "wet", "thanni", "nanai", "nanan", "nana", "color poid", "faded", "crinkl"]):
            return {
                "reply": self._handle_washed_notes(is_tamil=is_ta),
                "suggested_prompts": [
                    "Tape joined note exchange",
                    "Torn note bank exchange rules",
                    "5-second shopkeeper counter test"
                ] if not is_ta else [
                    "டேப் ஒட்டிய நோட்டை மாற்றுவது?",
                    "கிழிந்த நோட்டு வங்கி விதிமுறைகள்",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"🌊 Soiled / Wet Note Guide ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 4. Cello-Tape / Joined Notes (2-piece repair)
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["tape", "cello", "rendaa", "two piece", "otti", "joined", "stick"]):
            return {
                "reply": self._handle_taped_notes(is_tamil=is_ta),
                "suggested_prompts": [
                    "Torn note refund rules",
                    "Bank cashier refuse panna enna pannanum?",
                    "5-second shopkeeper counter test"
                ] if not is_ta else [
                    "கிழிந்த நோட்டு ரீபண்ட் விதிகள்",
                    "வங்கி கேஷியர் மறுத்தால் என்ன செய்வது?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"🩹 Taped Note Exchange ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 5. Toy Money / Children Bank of India / Churan Note Scam
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["children bank", "full of fun", "toy", "bomma", "churan", "cinema note", "bal bank", "serial note"]):
            return {
                "reply": self._handle_toy_money(is_tamil=is_ta),
                "suggested_prompts": [
                    "Will police arrest me for fake note?",
                    "5-second shopkeeper counter test",
                    "How to politely decline suspect note?"
                ] if not is_ta else [
                    "போலீஸ் என்னை கைது செய்யுமா?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "கஸ்டமரிடம் நோட்டை மறுப்பது எப்படி?"
                ],
                "badge": f"🤡 Toy Money Warning ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 6. Peeling / Glued Security Thread (Foil sticker forgery)
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["peel", "foil", "ribbon", "sticker", "thread pinju", "thread loose", "glued thread"]):
            return {
                "reply": self._handle_peeling_thread(is_tamil=is_ta),
                "suggested_prompts": [
                    "5-second shopkeeper counter test",
                    "₹500 security thread test",
                    "ATM fake note procedure"
                ] if not is_ta else [
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "₹500 செக்யூரிட்டி த்ரெட் சோதனை",
                    "ATM போலி நோட்டு புகார்"
                ],
                "badge": f"🪡 Security Thread Audit ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 7. Bank Cashier Refusal & Banking Ombudsman Escalation
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["cashier refuse", "bank refuse", "maatha mudiyadhu", "bank eduka mat", "vaanga mat", "ombudsman", "bank fight"]):
            return {
                "reply": self._handle_bank_refusal(is_tamil=is_ta),
                "suggested_prompts": [
                    "Torn note bank exchange rules",
                    "BNS Section 178 to 182 penalties",
                    "Tape joined note exchange"
                ] if not is_ta else [
                    "கிழிந்த நோட்டு மாற்று விதிகள்",
                    "BNS சட்டம் 178 முதல் 182 வரை தண்டனை",
                    "டேப் ஒட்டிய நோட்டு மாற்றுவது"
                ],
                "badge": f"🏛️ RBI Citizen Rights & Ombudsman ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 8. Duplicate Serial Numbers & Star (*) Series
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["duplicate serial", "same number", "ore number", "ore serial", "two notes same", "identical number", "star note"]):
            return {
                "reply": self._handle_duplicate_serial(is_tamil=is_ta),
                "suggested_prompts": [
                    "5-second counter test",
                    "Will police arrest me for fake note?",
                    "ATM fake note procedure"
                ] if not is_ta else [
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "போலீஸ் என்னை கைது செய்யுமா?",
                    "ATM போலி நோட்டு புகார்"
                ],
                "badge": f"🪪 Duplicate Serial & Star Note ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 9. Burnt / Acid / Charred Notes
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["burnt", "fire", "thee", "karugi", "acid"]):
            return {
                "reply": self._handle_burnt_notes(is_tamil=is_ta),
                "suggested_prompts": [
                    "Torn note bank exchange rules",
                    "Bank cashier refusing exchange",
                    "5-second counter test"
                ] if not is_ta else [
                    "கிழிந்த நோட்டு வங்கி விதிகள்",
                    "வங்கி கேஷியர் மறுத்தால் என்ன செய்வது?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"🪙 Burnt / Charred Note Adjudication ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 10. Old Demonetized ₹500 & ₹1000 Notes
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["old 500", "old 1000", "pazhaya 500", "pazhaya 1000", "demonetized", "2016 note", "chelladha note"]):
            return {
                "reply": self._handle_demonetized_notes(is_tamil=is_ta),
                "suggested_prompts": [
                    "₹2000 note legal status today",
                    "Will police arrest me for fake note?",
                    "5-second counter test"
                ] if not is_ta else [
                    "₹2000 நோட்டு செல்லுமா?",
                    "போலீஸ் என்னை கைது செய்யுமா?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"🏷️ Demonetized Currency Rule ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 11. Live Serial Number Format Check (e.g. "4AB 123456", "3AA*891029")
        # ---------------------------------------------------------------------
        if re.search(r'\b[0-9][A-Z]{2}\s*[\*]?\s*[0-9]{6}\b', text.upper()):
            return {
                "reply": self._handle_serial_number_validator(text, is_tamil=is_ta),
                "suggested_prompts": [
                    "Duplicate serial number check",
                    "5-second shopkeeper counter test",
                    "₹500 security thread test"
                ] if not is_ta else [
                    "ஒரே சீரியல் நம்பர் சோதனை",
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "₹500 செக்யூரிட்டி த்ரெட் சோதனை"
                ],
                "badge": f"🔢 Serial Number Live Audit ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 12. Active Photo Diagnostic Failure Troubleshooting (Why did photo fail?)
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["why fail", "why fake", "low score", "score kammi", "en note yen fake", "problem enna", "photo problem", "my scan", "en scan", "why did this", "result explain", "inda note"]):
            return {
                "reply": self._handle_photo_diagnostic(context, lower, is_tamil=is_ta),
                "suggested_prompts": [
                    "How to crop note properly?",
                    "5-second shopkeeper counter test",
                    "₹500 security features"
                ] if not is_ta else [
                    "நோட்டை சரியாக எடுப்பது எப்படி?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "₹500 பாதுகாப்பு அம்சங்கள்"
                ],
                "badge": f"🔍 Real-Time Photo Diagnostic ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 13. Direct Real-Time Problems Directory Menu (Triggered if user says "real time problem")
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["real time problem", "realtime problem", "waste", "problem theva", "prachanai", "daily problem", "real problems", "actual problem", "problem list"]):
            return {
                "reply": self._handle_real_time_problems_directory(is_tamil=is_ta),
                "suggested_prompts": self.get_suggested_prompts(is_tamil=is_ta),
                "badge": f"🚨 Real-Time Problem Directory ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 14. 5-Second Shopkeeper Counter Test
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["5 second", "5 sec", "counter test", "shop", "kadai", "kalla", "cashier", "epdi quick", "how to check quickly", "quick test", "nodiyil"]):
            return {
                "reply": self._handle_shopkeeper_counter_test(is_tamil=is_ta),
                "suggested_prompts": [
                    "How to politely decline suspect note?",
                    "Phone torch night test",
                    "Fake note vandha BNS 2023 law"
                ] if not is_ta else [
                    "கஸ்டமரிடம் மறுப்பது எப்படி?",
                    "இரவு நேர டார்ச் சோதனை",
                    "BNS 2023 சட்டப் பாதுகாப்பு"
                ],
                "badge": f"🏪 Retail Counter Guide ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 15. ATM Fake Note Incident
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["atm", "atm fake", "atm counterfeit", "atm money fake", "atm machine la"]):
            return {
                "reply": self._handle_atm_fake_note_incident(is_tamil=is_ta),
                "suggested_prompts": [
                    "Will bank refund ATM fake note?",
                    "What is RBI Annex-III form?",
                    "5-second counter test"
                ] if not is_ta else [
                    "வங்கி ஏடிஎம் பணத்தை ரீபண்ட் தருமா?",
                    "RBI Annex-III படிவம் என்றால் என்ன?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"🏧 ATM Incident Helper ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 16. CDM Cash Deposit Machine Rejection Troubleshooter
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["cdm", "machine reject", "machine edhuka", "cash deposit", "machine accept", "machine thirumba"]):
            return {
                "reply": self._handle_cdm_machine_rejection(is_tamil=is_ta),
                "suggested_prompts": [
                    "Torn note bank exchange rules",
                    "5-second shopkeeper counter test",
                    "₹500 note dimensions"
                ] if not is_ta else [
                    "கிழிந்த நோட்டு மாற்று விதிகள்",
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "₹500 நோட்டு அளவுகள்"
                ],
                "badge": f"🏦 CDM Machine Troubleshooter ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 17. Torn / Soiled Note Exchange General Rules
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["torn", "kizhinja", "soiled", "damaged", "mutilated", "exchange", "matha mudiyuma", "mathalama"]):
            return {
                "reply": self._handle_soiled_torn_note_rules(is_tamil=is_ta),
                "suggested_prompts": [
                    "Will bank charge fee for exchange?",
                    "Do I need bank account to exchange?",
                    "5-second counter test"
                ] if not is_ta else [
                    "வங்கி கட்டணம் பிடிக்குமா?",
                    "அக்கவுண்ட் இல்லாமல் மாற்றலாமா?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"💵 RBI Note Refund Rules ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 18. Police Arrest & BNS 2023 Legal Shield
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["police", "arrest", "jail", "kaidhu", "case", "sattam", "bns", "ipc", "punish", "will police arrest me", "lawyer"]):
            return {
                "reply": self._handle_police_bns_protection(is_tamil=is_ta),
                "suggested_prompts": [
                    "BNS Section 178 to 182 penalties",
                    "RBI counterfeit impounding rule",
                    "ATM fake note procedure"
                ] if not is_ta else [
                    "BNS 178 முதல் 182 வரை தண்டனை",
                    "RBI கள்ள நோட்டு முத்திரை விதி",
                    "ATM போலி நோட்டு புகார்"
                ],
                "badge": f"⚖️ BNS 2023 Legal Shield ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 19. Phone Torch Night Test
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["torch", "flashlight", "night", "dark", "iruttu", "petrol bunk", "auto driver", "phone light"]):
            return {
                "reply": self._handle_phone_torch_test(is_tamil=is_ta),
                "suggested_prompts": [
                    "5-second counter test",
                    "₹500 security thread test",
                    "How to decline fake note politely?"
                ] if not is_ta else [
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "₹500 பாதுகாப்பு கம்பி சோதனை",
                    "கஸ்டமரிடம் மறுப்பது எப்படி?"
                ],
                "badge": f"🔦 Night & Torch Test ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 20. Polite Customer Rejection Script
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["decline", "customer", "sollanum", "reject", "maruka", "sandai", "conflict", "polite"]):
            return {
                "reply": self._handle_polite_decline_script(is_tamil=is_ta),
                "suggested_prompts": [
                    "5-second counter test",
                    "BNS 2023 fake note law",
                    "ATM fake note procedure"
                ] if not is_ta else [
                    "5-நொடி கல்லாப்பெட்டி சோதனை",
                    "BNS 2023 கள்ள நோட்டு சட்டம்",
                    "ATM போலி நோட்டு புகார்"
                ],
                "badge": f"🤝 Retailer Script ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 21. Dimension & Physical Geometry AI
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["dimension", "dimensions", "alavu", "size maari", "size mari", "alavu maari", "alavu mari", "mari iruku", "mari irruku", "different size", "aspect ratio", "ratio", "size preedict", "dimension predict"]):
            return {
                "reply": self._handle_dimensions(is_tamil=is_ta),
                "suggested_prompts": [
                    "₹500 note true dimensions",
                    "How does dimension prediction work?",
                    "5-second counter test"
                ] if not is_ta else [
                    "₹500 நோட்டின் உண்மையான அளவு",
                    "அளவு கணிப்பது எப்படி?",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"📐 Dimension & Geometry AI ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 21B. User asking how to ask questions / ask me anything / answer matching query
        # ---------------------------------------------------------------------
        if any(w in lower for w in [
            "kekra question", "kekkura kelvi", "kelvikku", "answer koodu", "answer kudu",
            "answer pannu", "answer sollu", "pathil sollu", "badhil sollu", "ask question",
            "enna kekkalam", "what can i ask", "how to ask", "how can you help"
        ]):
            if is_ta:
                reply_text = (
                    "### 💬 கண்டிப்பா! நீங்கள் எந்த கேள்வி வேண்டுமானாலும் கேட்கலாம் (Ask Me Anything)\n\n"
                    "நான் **CurrencyGuard AI** — இந்திய கரன்சி, RBI வங்கி விதிமுறைகள் மற்றும் BNS 2023 சட்ட வழிகாட்டி.\n\n"
                    "**நீங்கள் உடனே கேட்கக்கூடிய முக்கிய கேள்விகள்:**\n"
                    "* 🖊️ **பேனா கிறுக்கல் நோட்டு:** நோட்டில் பேனா/நம்பர் எழுதியிருந்தால் செல்லுமா? (Type: *'pen mark'*)\n"
                    "* 🌊 **நனைந்த நோட்டு:** வாஷிங் மெஷினில் துவைக்கப்பட்ட நோட்டை எப்படி மாற்றுவது? (Type: *'wet note'*)\n"
                    "* 🩹 **டேப் ஒட்டிய நோட்டு:** இரண்டாக கிழிந்து டேப் ஒட்டினால் வங்கி ஏற்குமா? (Type: *'tape note'*)\n"
                    "* 🧮 **கிழிந்த நோட்டு ரீபண்ட்:** நோட்டின் பரப்பளவை சொன்னால் உடனே கணக்கிடுவேன் (எ.கா: *'500 note 60%'*)\n"
                    "* 🤡 **பொம்மை பணம்:** சில்லறையில் Children Bank நோட்டு வந்தால் என்ன செய்வது? (Type: *'children bank'*)\n"
                    "* 🏧 **ஏடிஎம் போலி நோட்டு:** ATM-ல் போலி நோட்டு வந்தால் 100% ரீபண்ட் பெறுவது எப்படி? (Type: *'ATM fake note'*)\n"
                    "* 🏛️ **வங்கி கேஷியர் மறுத்தால்:** கிழிந்த நோட்டை மாற்ற மறுத்தால் Ombudsman புகார் செய்வது எப்படி? (Type: *'bank refuse'*)\n"
                    "* ⚖️ **சட்டப் பாதுகாப்பு:** போலி நோட்டு கைக்கு வந்தால் போலீஸ் கைது செய்யுமா? (Type: *'police'*)\n"
                    "* 🏪 **5-நொடி கல்லாப்பெட்டி சோதனை:** மெஷின் இல்லாமல் போலி நோட்டை அறிவது எப்படி? (Type: *'5 second'*)\n\n"
                    "👉 உங்கள் கேள்வியை கீழே உள்ள உள்ளீட்டுப் பெட்டியில் (Input box) தட்டச்சு செய்யுங்கள் அல்லது மைக்ரோஃபோனை கிளிக் செய்து தமிழில் பேசுங்கள்!"
                )
            else:
                reply_text = (
                    "### 💬 Absolutely! You can ask me any question about Indian Currency & RBI Rules\n\n"
                    "I am **CurrencyGuard AI** — your dedicated Indian Banknote Authentication and Banking Law assistant.\n\n"
                    "**Everyday Real-World Problems You Can Ask Me:**\n"
                    "* 🖊️ **Pen Marks & Writing:** Is a note with numbers or pen scribbling legal tender? (Type: *'pen mark'*)\n"
                    "* 🌊 **Washed / Wet Notes:** How to exchange a banknote washed in a washing machine? (Type: *'wet note'*)\n"
                    "* 🩹 **Cello-Taped Notes:** Can a note torn into pieces and taped be exchanged? (Type: *'tape note'*)\n"
                    "* 🧮 **Torn Note Refund Calculator:** Tell me the remaining area (e.g. *'500 note 60%'*), I will compute your cash refund!\n"
                    "* 🤡 **Children Bank Toy Notes:** Received toy or amusement money in change? (Type: *'children bank'*)\n"
                    "* 🏧 **ATM Counterfeit Notes:** How to claim 100% bank compensation using CCTV proof? (Type: *'ATM fake note'*)\n"
                    "* 🏛️ **Bank Cashier Refusal:** How to file an RBI Ombudsman complaint if branch refuses? (Type: *'bank refuse'*)\n"
                    "* ⚖️ **Police & Legal Shield:** Will police arrest me if I unknowingly received a fake note? (Type: *'police'*)\n"
                    "* 🏪 **5-Second Counter Test:** How to verify a note in 5 seconds at retail counters? (Type: *'5 second'*)\n\n"
                    "👉 Type your question in the box below or click the microphone to speak!"
                )
            return {
                "reply": reply_text,
                "suggested_prompts": self.get_suggested_prompts(is_tamil=is_ta),
                "badge": f"💬 AI Assistant Ready ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 22. Accuracy / 70% Score Guide
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["70%", "70 %", "harudhu", "varudhu", "varuthu", "score kammi", "score low", "original note 70"]):
            return {
                "reply": self._handle_low_score(is_tamil=is_ta),
                "suggested_prompts": [
                    "How to crop note properly?",
                    "₹500 security thread test",
                    "5-second counter test"
                ] if not is_ta else [
                    "நோட்டை சரியாக கிராப் செய்வது எப்படி?",
                    "₹500 பாதுகாப்பு கம்பி சோதனை",
                    "5-நொடி கல்லாப்பெட்டி சோதனை"
                ],
                "badge": f"📸 Accuracy Guide ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 23. General Fake Note Received Guidelines
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["fake note vantha", "fake currency vantha", "enna pannanum", "what to do if fake", "counterfeit received", "report fake"]):
            return {
                "reply": self._handle_fake_note_guidelines(is_tamil=is_ta),
                "suggested_prompts": [
                    "RBI impounding procedure",
                    "Will police arrest me for fake note?",
                    "ATM fake note procedure"
                ] if not is_ta else [
                    "RBI முத்திரை குத்தும் முறை",
                    "போலீஸ் என்னை கைது செய்யுமா?",
                    "ATM போலி நோட்டு புகார்"
                ],
                "badge": f"🚨 RBI Compliance ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 24. Specific Denominations Specs
        # ---------------------------------------------------------------------
        for d in ["2000", "500", "200", "100", "50", "20", "10"]:
            if d in lower:
                return {
                    "reply": self._get_denom_info(d, is_tamil=is_ta),
                    "suggested_prompts": [f"₹{d} bleed lines", f"₹{d} dimensions", "5-second counter test"] if not is_ta else [f"₹{d} பிளீட் கோடுகள்", f"₹{d} அளவுகள்", "5-நொடி கல்லாப்பெட்டி சோதனை"],
                    "badge": f"₹{d} Security Spec ({'தமிழ்' if is_ta else 'EN'})",
                    "timestamp": now_time
                }

        # ---------------------------------------------------------------------
        # 25. General Greetings
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["hi", "hello", "vanakkam", "hey", "help", "who are you", "yaaru"]):
            return {
                "reply": self.get_welcome_message(is_tamil=is_ta),
                "suggested_prompts": self.get_suggested_prompts(is_tamil=is_ta),
                "badge": f"AI Real-Time Assistant ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 26. Dedicated RAG Query or RAG Pipeline Explanation
        # ---------------------------------------------------------------------
        if any(w in lower for w in ["rag", "retrieval augmented", "rag use pannu", "rag engine", "rag model"]):
            rag_info_ta = (
                "### 🧠 CurrencyGuard AI Hybrid RAG Engine (செயல்பாட்டு விளக்கம்):\n\n"
                "இந்த அமைப்பில் **Retrieval-Augmented Generation (RAG)** ஒருங்கிணைக்கப்பட்டுள்ளது:\n\n"
                "1. **📚 அறிவுக் களஞ்சியம் (Knowledge Corpus)**:\n"
                "   * **BNS 2023 (பிரிவுகள் 178–182)**: கள்ள நோட்டு தயாரிப்பு, புழக்கத்தில் விடுதல், மற்றும் அப்பாவிகளுக்கான சட்டப் பாதுகாப்பு.\n"
                "   * **RBI Master Direction 2025**: நோட்டு பறிமுதல் (Impounding), Annex-I ரசீது, 4 நோட்டுகள் வரை மாதாந்திர அறிக்கை, 5+ நோட்டுகளுக்கு உடனடி FIR.\n"
                "   * **RBI Clean Note Policy & Note Refund Rules**: 80% பகுதிக்கு 100% ரீபண்ட், 40-79% பகுதிக்கு 50% ரீபண்ட், பேனா கிறுக்கல் நோட்டுகள் சட்டப்பூர்வமானவை.\n"
                "   * **ATM Disputed Currency Protocol (Annex-III)**: CCTV ஆதாரத்துடன் இழப்பீடு பெறும் முறை.\n"
                "   * **7-நோட்டுகளின் உண்மையான அளவுகள் & பிளீட் கோடுகள்**: ₹10 முதல் ₹2000 வரை.\n\n"
                "2. **🔍 ஹைப்ரிட் வெக்டர் தேடல் (TF-IDF + N-Gram Semantic Matching)**:\n"
                "   * நீங்கள் **Tanglish-ல்** (*'notela pen ezhudhirundha bank edukkuma'*, *'washing machine-la nananjiruchu'*) கேட்டாலும், நொடிக் கணக்கில் சரியான சட்டப்பிரிவை எடுத்து தருகிறது.\n\n"
                "3. **⚡ Grounded Generation**:\n"
                "   * இணையம் / Gemini API Key இருந்தால் நரம்பியல் முறையில் விரிவான பதிலையும், ஆஃப்லைனில் துல்லியமான அதிகாரப்பூர்வ வழிகாட்டலையும் மேற்கோள்களுடன் (Citations) வழங்குகிறது!\n\n"
                "👉 இப்போது நீங்கள் எந்த சந்தேகத்தையும் நேரடியான மொழியில் கேட்கலாம்!"
            )
            rag_info_en = (
                "### 🧠 CurrencyGuard AI Hybrid RAG Engine (Architecture Overview):\n\n"
                "This application integrates a specialized **Retrieval-Augmented Generation (RAG)** pipeline:\n\n"
                "1. **📚 Ground Truth Knowledge Corpus**:\n"
                "   * **BNS 2023 (Sections 178–182)**: Counterfeiting offences, circulation bans, and *Mens Rea* protection for bona-fide victims.\n"
                "   * **RBI Master Direction 2025**: Compulsory impounding, Form Annex-I receipts, police reporting threshold (<=4 notes monthly report, >=5 notes FIR).\n"
                "   * **RBI Note Refund Rules**: Area-based cash refund calculation (>=80% full, 40-79% half), pen marks legal tender validity.\n"
                "   * **ATM Dispute Protocol (Annex-III)**: CCTV camera verification and replacement procedure.\n"
                "   * **RBI CVPS Standards**: 7-denomination physical dimensions, aspect ratios, and tactile bleed lines.\n\n"
                "2. **🔍 Hybrid Vector Retrieval (Sublinear TF-IDF + Character/Word N-Grams)**:\n"
                "   * Seamlessly resolves bilingual English, Tamil, and Tanglish queries (*'rendaa kizhiji tape ottina note maathalama'*).\n\n"
                "3. **⚡ Grounded Context Synthesis**:\n"
                "   * Synthesizes authoritative answers with statutory legal citations both 100% offline and via Gemini 1.5 Flash when connected."
            )
            return {
                "reply": rag_info_ta if is_ta else rag_info_en,
                "suggested_prompts": [
                    "Will police arrest me for fake note?",
                    "500 note 60% refund calculator",
                    "Is pen written note legal tender?"
                ] if not is_ta else [
                    "போலீஸ் என்னை கைது செய்யுமா?",
                    "500 note 60% ரீபண்ட் கணக்கீடு",
                    "நோட்டில் பேனா எழுதினால் செல்லுமா?"
                ],
                "badge": f"🧠 RAG Architecture ({'தமிழ்' if is_ta else 'EN'})",
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 27. Neural Generative Synthesis via Google Gemini (if active)
        # ---------------------------------------------------------------------
        if self.gemini_engine and self.gemini_engine.is_configured():
            try:
                gemini_res = self.gemini_engine.generate_response(
                    message=text,
                    context=context,
                    history=history,
                    lang=lang
                )
                if gemini_res and gemini_res.get("reply"):
                    return {
                        "reply": gemini_res["reply"],
                        "suggested_prompts": gemini_res.get("suggested_prompts", self.get_suggested_prompts(is_tamil=is_ta)[:3]),
                        "badge": gemini_res.get("badge", f"✨ Gemini Neural ({'தமிழ்' if is_ta else 'EN'})"),
                        "timestamp": now_time,
                        "mode": "gemini_neural",
                        "model": gemini_res.get("model", "gemini-3.5-flash-lite")
                    }
            except Exception:
                pass

        # ---------------------------------------------------------------------
        # 28. Hybrid RAG Semantic Retrieval & Grounded Generation
        # ---------------------------------------------------------------------
        rag_result = self.rag_engine.generate_grounded_response(
            query=text,
            context_scan=context,
            lang="tamil" if is_ta else "english"
        )
        if rag_result.get("mode") != "rag_fallback":
            return {
                "reply": rag_result["reply"],
                "suggested_prompts": self.get_suggested_prompts(is_tamil=is_ta)[:3],
                "badge": rag_result.get("badge", f"🛡️ RAG Grounded ({'தமிழ்' if is_ta else 'EN'})"),
                "timestamp": now_time
            }

        # ---------------------------------------------------------------------
        # 28. Fallback with Direct Problem Solver Menu (When no RAG chunk matches)
        # ---------------------------------------------------------------------
        if is_ta:
            fallback_text = (
                f"நீங்கள் கேட்டது: **'{text}'**.\n\n"
                "**உடனடி நிஜ வாழ்க்கை பிரச்சனைகள் தீர்வு பட்டியல் (Real-World Solutions):**\n"
                "1. 🖊️ **பேனா கிறுக்கல் நோட்டு செல்லுமா?** -> Type *'pen mark'*\n"
                "2. 🌊 **துவைக்கப்பட்ட / நனைந்த நோட்டை மாற்றுவது எப்படி?** -> Type *'washing machine'*\n"
                "3. 🩹 **செலோடேப் ஒட்டிய நோட்டை மாற்ற முடியுமா?** -> Type *'tape note'*\n"
                "4. 🧮 **கிழிந்த நோட்டு ரீபண்ட் கணக்கீடு** -> Type *'500 note 60%'*\n"
                "5. 🤡 **Children Bank பொம்மை பணம் சில்லறையில் வந்தால்?** -> Type *'children bank'*\n"
                "6. 🏛️ **வங்கி கேஷியர் மாற்ற மறுத்தால் புகார் செய்வது?** -> Type *'bank refuse'*\n"
                "7. 🚨 **போலி நோட்டு வந்தால் யாரிடம் புகார் செய்வது?** -> Type *'complaint'*\n"
                "8. 🏪 **5-நொடி கல்லாப்பெட்டி சோதனை** -> Type *'5-second test'*\n"
                "9. 🏧 **ஏடிஎம்-ல் போலி நோட்டு வந்தால் ரீபண்ட் பெறுவது?** -> Type *'ATM fake note'*"
            )
        else:
            fallback_text = (
                f"You asked: **'{text}'**.\n\n"
                "**Instant Real-World Currency Problem Solutions:**\n"
                "1. 🖊️ **Is a pen-written note legal tender?** -> Type *'pen mark'*\n"
                "2. 🌊 **How to exchange a note washed in washing machine?** -> Type *'washing machine'*\n"
                "3. 🩹 **Can I exchange a cello-taped note in bank?** -> Type *'tape note'*\n"
                "4. 🧮 **Live Torn Note Refund Calculator** -> Type *'500 note 60%'*\n"
                "5. 🤡 **Received a Children Bank toy note in change?** -> Type *'children bank'*\n"
                "6. 🏛️ **Bank cashier refuses to exchange soiled note?** -> Type *'bank refuse'*\n"
                "7. 🚨 **Whom and where to complain if fake note received?** -> Type *'complaint'*\n"
                "8. 🏪 **5-Second Retail Counter Test** -> Type *'5-second test'*\n"
                "9. 🏧 **ATM gave fake note - Compensation protocol** -> Type *'ATM fake note'*"
            )

        return {
            "reply": fallback_text,
            "suggested_prompts": self.get_suggested_prompts(is_tamil=is_ta),
            "badge": f"🚨 Problem Solver ({'தமிழ்' if is_ta else 'EN'})",
            "timestamp": now_time
        }

    # =========================================================================
    # BILINGUAL HANDLER IMPLEMENTATIONS
    # =========================================================================

    def _handle_complaint_authorities(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🚨 போலி நோட்டு வந்தால் யாரிடம், எங்கு புகார் செய்வது? (Official Complaint Authorities)\n\n"
                "உங்கள் கைக்கு தெரியாமல் போலி நோட்டு வந்துவிட்டால், **பயப்படாமல் கீழ்வரும் 5 அதிகார அமைப்புகளில் புகார் அளிக்கலாம்**:\n\n"
                "#### 1. 🏦 உங்கள் அருகிலுள்ள வணிக வங்கி கிளை (Bank Branch Manager & Cash Counter)\n"
                "* **உடனடி தீர்வு**: SBI, Indian Bank, Canara Bank, HDFC, ICICI போன்ற எந்த ஒரு பொதுத்துறை/தனியார் வங்கிக் கிளையிலும் ஒப்படைக்கலாம்.\n"
                "* **கட்டாயம் பெற வேண்டிய ரசீது**: வங்கி அதிகாரி நோட்டை வாங்கி **'COUNTERFEIT BANKNOTE IMPOUNDED'** என்று முத்திரை குத்தி, உங்களுக்கு **Form Annex-I ரசீது (Acknowledgment Receipt)** தருவார்.\n"
                "* **சட்டப் பாதுகாப்பு**: நீங்களாக முன்வந்து வங்கியில் ஒப்படைக்கும்போது நீங்கள் **பாதிக்கப்பட்டவரே (Bona-fide Victim)** தவிர குற்றவாளி அல்ல! BNS Section 179-ன் கீழ் காவல் துறை உங்களை கைது செய்ய முடியாது.\n\n"
                "#### 2. 👮 உள்ளூர் காவல் நிலையம் (Jurisdictional Police Station)\n"
                "* **எப்போது செல்ல வேண்டும்?**:\n"
                "  * யாரேனும் தெரிந்தே உங்களிடம் போலி நோட்டைக் கொடுத்தாலோ, அல்லது 5 அல்லது அதற்கு மேற்பட்ட நோட்டுகள் ஒரே பரிவர்த்தனையில் வந்தாலோ.\n"
                "  * காவல் நிலையத்தில் **Bharatiya Nyaya Sanhita (BNS) 2023 Section 178–182** கீழ் உடனடியாக **முதல் தகவல் அறிக்கை (FIR)** பதிவு செய்யப்படும்.\n"
                "* **1 முதல் 4 நோட்டுகள் விதி**: 1 முதல் 4 நோட்டுகள் வரை இருந்தால் பொதுமக்கள் மீது FIR பதியப்பட மாட்டாது; வங்கியே காவல் துறைக்கு மாதாந்திர அறிக்கையாக அனுப்பும்.\n\n"
                "#### 3. 💻 தேசிய சைபர் க்ரைம் உதவி எண் & போர்ட்டல் (Online / Delivery Scams)\n"
                "* **எப்போது?**: Amazon, Flipkart அல்லது பார்சல் டெலிவரியில் COD பணமாக போலி நோட்டுகள் வந்தால்:\n"
                "* **அவசர உதவி எண்**: 📞 **1930** (National Cyber Crime Helpline - 24/7)\n"
                "* **அதிகாரப்பூர்வ வலைதளம்**: 🌐 [cybercrime.gov.in](https://cybercrime.gov.in)\n\n"
                "#### 4. ⚖️ பொருளாதார குற்றப்பிரிவு (Economic Offences Wing - EOW / CB-CID)\n"
                "* **எப்போது?**: கள்ள நோட்டு அச்சிடும் ரகசிய கும்பல் அல்லது பெருமளவிலான ஏமாற்று நெட்வொர்க் பற்றி தகவல் தெரிந்தால்:\n"
                "* **தொடர்பு**: தமிழ்நாடு காவல் துறை EOW தலைமையகம் அல்லது மாவட்ட காவல் கண்காணிப்பாளர் (SP) அலுவலகம்.\n\n"
                "#### 5. 🏛️ வங்கி அதிகாரி Annex-I ரசீது தர மறுத்தால் (RBI Banking Ombudsman)\n"
                "* **எப்போது?**: வங்கி கேஷியர் நோட்டை வாங்க மறுத்தாலோ அல்லது ரசீது தராமல் நோட்டை பறிமுதல் செய்தாலோ:\n"
                "* **புகார் தளம்**: 🌐 [cms.rbi.org.in](https://cms.rbi.org.in) (RBI Complaint Management System)."
            )
        else:
            return (
                "### 🚨 Fake Note Received? Whom & Where To Complain (Official Reporting Protocol)\n\n"
                "If you encounter or have received a counterfeit Indian banknote, **do NOT panic and do NOT attempt to recirculate it**. Here is the official 5-tier reporting procedure:\n\n"
                "#### 1. 🏦 Any Commercial Bank Branch (Immediate Tender & Zero Liability)\n"
                "* **Action**: Present the suspect banknote to the Branch Manager or Cashier at any scheduled commercial bank (SBI, HDFC, ICICI, Canara, etc.).\n"
                "* **Mandatory Receipt**: The bank must impound the note with a stamp reading **'COUNTERFEIT BANKNOTE IMPOUNDED'** and issue you an official stamped receipt (**Form Annex-I**).\n"
                "* **Statutory Immunity**: Under **Bharatiya Nyaya Sanhita (BNS) 2023 Section 179**, voluntary reporting proves absence of fraudulent intent (*Mens Rea*). You cannot be prosecuted.\n\n"
                "#### 2. 👮 Local Jurisdictional Police Station (First Information Report - FIR)\n"
                "* **When Required**:\n"
                "  * If an individual deliberately tried to pass a fake note to you, or if **5 or more counterfeit notes** are detected in a single transaction.\n"
                "  * Police will register an FIR under **BNS 2023 Sections 178–182** for criminal investigation.\n"
                "* **1 to 4 Notes Rule**: Up to 4 counterfeit notes do NOT attract an individual FIR against innocent handlers; the bank files a consolidated monthly report to District Police.\n\n"
                "#### 3. 💻 National Cyber Crime Helpline & Portal (E-Commerce / Delivery Scams)\n"
                "* **When Required**: For fake notes received via cash-on-delivery (COD) e-commerce parcels, online buy/sell exchanges, or financial scams:\n"
                "* **Toll-Free Helpline**: 📞 **1930** (Available 24/7)\n"
                "* **Official Portal**: 🌐 [cybercrime.gov.in](https://cybercrime.gov.in)\n\n"
                "#### 4. ⚖️ Economic Offences Wing (EOW) & Crime Branch CID\n"
                "* **When Required**: For tips on fake currency printing operations, distribution rackets, or large counterfeit syndicates:\n"
                "* **Contact**: State Police Headquarters Economic Offences Wing (EOW) or District Superintendent of Police.\n\n"
                "#### 5. 🏛️ If Bank Teller Refuses to Issue Form Annex-I Receipt (RBI Banking Ombudsman)\n"
                "* **When Required**: If any bank branch refuses to accept the note or impounds it without issuing the mandatory Annex-I acknowledgment receipt:\n"
                "* **Online Portal**: 🌐 [cms.rbi.org.in](https://cms.rbi.org.in) (RBI Complaint Management System)."
            )

    def _handle_interactive_torn_calc(self, text: str, lower: str, is_tamil: bool) -> str:
        pct_match = re.search(r'(\d{1,3})\s*%', lower)
        pct = int(pct_match.group(1)) if pct_match else None

        denom = 500
        for d in [2000, 500, 200, 100, 50, 20, 10]:
            if str(d) in lower:
                denom = d
                break

        if pct is None:
            pct = 50 if ("paadhi" in lower or "half" in lower) else 60

        if pct >= 80:
            refund = denom
            rate = "100% (முழுப் பணம்)" if is_tamil else "100% Full Value"
            verdict = "FULL REFUND (முழு ரீபண்ட் தகுதி)" if is_tamil else "FULL REFUND ELIGIBLE"
        elif pct >= 40:
            refund = denom * 0.5
            rate = "50% (பாதிப் பணம்)" if is_tamil else "50% Half Value"
            verdict = "HALF REFUND (பாதி ரீபண்ட் தகுதி)" if is_tamil else "HALF REFUND ELIGIBLE"
        else:
            refund = 0
            rate = "0% (பணம் கிடைக்காது)" if is_tamil else "0% (No Value)"
            verdict = "REJECTED (குறைந்த பரப்பளவு)" if is_tamil else "REJECTED (<40% Area)"

        if is_tamil:
            return (
                f"### 🧮 நேரடி கிழிந்த நோட்டு ரீபண்ட் கணக்கீடு (Live RBI Refund Calculator)\n\n"
                f"- **நோட்டின் மதிப்பு (Denomination)**: ₹{denom}\n"
                f"- **மீதமுள்ள பரப்பளவு (Remaining Area)**: `{pct}%`\n"
                f"- **RBI தகுதி நிலை**: **{verdict}**\n"
                f"- **உங்களுக்கு வங்கியில் கிடைக்கும் நேரடி பணம்**: 💰 **₹{refund:g}** ({rate})\n\n"
                f"#### வங்கியில் பணம் வாங்கும் எளிய வழிமுறை (Zero Hassle Steps):\n"
                f"1. **அக்கவுண்ட் தேவையில்லை**: எந்த ஒரு பொதுத்துறை அல்லது தனியார் வங்கி கிளையிலும் (SBI, HDFC, Canara, etc.) நீங்கள் நேரடியாக பணமாக மாற்றிக்கொள்ளலாம். கணக்கு இருக்க வேண்டிய கட்டாயமில்லை.\n"
                f"2. **கட்டணம் கிடையாது**: 20 நோட்டுகள் அல்லது ₹5,000 மதிப்பு வரை மாற்ற வங்கிகள் **எந்த சர்வீஸ் கட்டணமும் வசூலிக்கக் கூடாது** (RBI Master Direction on Note Exchange Facility).\n"
                f"3. **கேஷியரிடம் கேட்க வேண்டியது**: கேஷியரிடம் கொடுத்து *'RBI Note Refund Rules-ன் படி Soiled/Mutilated Note-ஆக மாற்றிக் கொடுங்கள்'* என்று கேட்கவும்."
            )
        else:
            return (
                f"### 🧮 Live Torn Note RBI Refund Calculator\n\n"
                f"- **Banknote Denomination**: ₹{denom}\n"
                f"- **Remaining Surface Area**: `{pct}%`\n"
                f"- **RBI Note Refund Eligibility**: **{verdict}**\n"
                f"- **Calculated Cash Refund**: 💰 **₹{refund:g}** ({rate})\n\n"
                f"#### Simple Over-the-Counter Exchange Procedure:\n"
                f"1. **No Account Required**: You can walk into ANY public or private commercial bank branch (SBI, HDFC, ICICI, etc.) to exchange. Having a bank account is NOT mandatory.\n"
                f"2. **Zero Service Fee**: Banks are legally barred from charging fees for exchanging up to 20 soiled/mutilated notes or ₹5,000 value per day.\n"
                f"3. **What to Tell the Teller**: Request exchange under the *'RBI Master Direction on Note Exchange Facility (Clean Note Policy)'*."
            )

    def _handle_pen_marks(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🖊️ பேனா கிறுக்கல் / எண்கள் எழுதிய நோட்டு செல்லுமா? (RBI Clean Note Policy 2025)\n\n"
                "**நேரடி தீர்ப்பு (Direct Verdict): 100% சட்டப்படி செல்லும் (LEGAL TENDER)!**\n\n"
                "பொதுமக்கள் மற்றும் கடைக்காரர்கள் மத்தியில் *'பேனா எழுதிய நோட்டு செல்லாது'* என்ற மிகப்பெரிய தவறான வதந்தி நிலவுகிறது. உண்மை நிலவரம் இதுதான்:\n\n"
                "1. **RBI சட்டம் என்ன சொல்கிறது?**\n"
                "   * ரிசர்வ் வங்கி தனது **Clean Note Policy** மூலம் நோட்டுகளில் எண்கள் அல்லது பெயர்களை எழுத வேண்டாம் என்று பொதுமக்களுக்கு வேண்டுகோள் விடுத்துள்ளது.\n"
                "   * ஆனால், **பேனா எழுதப்பட்ட நோட்டுகளின் பணமதிப்பு ஒருபோதும் ரத்தாகாது!** அவை முழுமையான செல்லுபடியாகும் ரூபாய் நோட்டுகளே (Legal Tender).\n\n"
                "2. **கடைக்காரர் அல்லது பெட்ரோல் பங்க் வாங்க மறுத்தால்?**\n"
                "   * கடைக்காரரிடம் இது RBI-ன் அதிகாரப்பூர்வ விதி என்பதை புரிய வையுங்கள்.\n\n"
                "3. **வங்கிகள் கட்டாயம் வாங்க வேண்டும்:**\n"
                "   * ரிசர்வ் வங்கியின் உத்தரவுப்படி, எந்த ஒரு வங்கிக் கிளையும் பேனா எழுதப்பட்ட நோட்டுகளை வாங்க மறுக்கக் கூடாது. வங்கி கேஷியர் அதை வாங்கி உங்கள் கணக்கில் வரவு வைக்க வேண்டும் அல்லது புதிய நோட்டாக மாற்றிக் கொடுக்க வேண்டும்."
            )
        else:
            return (
                "### 🖊️ Is a Pen-Written or Scribbled Note Legal Tender? (RBI Clean Note Policy 2025)\n\n"
                "**Direct Verdict: 100% VALID & FULL LEGAL TENDER!**\n\n"
                "There is a widespread myth that banknotes scribbled with pen, numbers, or names are invalid. Here is the official Reserve Bank of India rule:\n\n"
                "1. **RBI Circular Mandate**:\n"
                "   * The RBI's **Clean Note Policy** appeals to the public not to write on currency to increase durability.\n"
                "   * However, writing on a banknote **DOES NOT invalidate its currency status or monetary value**. It remains 100% legal tender.\n\n"
                "2. **Retail Counters & Petrol Pumps**:\n"
                "   * Merchants who refuse notes with pen markings are acting on unfounded rumors.\n\n"
                "3. **Bank Acceptance Mandate**:\n"
                "   * Under RBI directives, **all commercial banks MUST accept scribbled/pen-marked notes** without deduction for deposit or over-the-counter exchange. Refusal is an actionable service deficiency."
            )

    def _handle_washed_notes(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🌊 வாஷிங் மெஷினில் துவைக்கப்பட்ட / தண்ணீரில் நனைந்த நோட்டு (Soiled Note Replacement)\n\n"
                "துணி துவைக்கும்போது பாக்கெட்டில் இருந்த நோட்டு நனைந்து, சாயம் வெளுத்து அல்லது சுருங்கிப் போய்விட்டதா? **பயப்பட வேண்டாம், இது போலி நோட்டு அல்ல!**\n\n"
                "1. **நோட்டுக்கு என்ன ஆனது? (Damage Assessment):**\n"
                "   * சோப்பு தூள் மற்றும் தண்ணீரில் உள்ள ரசாயனம் நோட்டின் மேற்பூச்சை (Starch sizing) கரைத்துவிடும். அதனால் பேப்பர் மிருதுவாகி, UV வெளிச்சத்தில் வெண்மையாக ஒளிரக்கூடும்.\n\n"
                "2. **முதலில் செய்ய வேண்டியது:**\n"
                "   * நோட்டை வெயிலில் அல்லது மின்விசிறி காற்றில் சமதளத்தில் வைத்து உலர வையுங்கள் (அயர்ன் பாக்ஸ் மூலம் அதிக சூடு வைக்காதீர்கள்).\n\n"
                "3. **100% புதிய நோட்டாக மாற்றுவது எப்படி?**\n"
                "   * RBI விதிப்படி, இது **'Soiled Banknote' (அழுக்கடைந்த நோட்டு)** என்று வகைப்படுத்தப்படும்.\n"
                "   * அருகில் உள்ள எந்த ஒரு வங்கிக் கிளையின் கவுண்டரிலும் கொடுத்து **உடனடியாக 100% முழுப் பணத்தையும் புதிய நோட்டாக மாற்றிக் கொள்ளலாம்!** வங்கி எந்த கட்டணமும் பிடிக்காது."
            )
        else:
            return (
                "### 🌊 Banknote Washed in Washing Machine / Wet & Faded (Soiled Note Replacement)\n\n"
                "If a banknote was accidentally washed in clothing and has lost color saturation or crinkled, **do NOT discard it—it is 100% genuine currency!**\n\n"
                "1. **Damage Assessment**:\n"
                "   * Detergents and bleaching agents dissolve the banknote paper's surface gelatin/starch sizing. The cotton paper softens and may fluoresce under UV light.\n\n"
                "2. **Drying Procedure**:\n"
                "   * Air-dry the note flat on clean paper towels under a ceiling fan. Avoid high heat or steam iron.\n\n"
                "3. **100% Bank Replacement**:\n"
                "   * Under the **RBI Note Refund Rules**, washed or bleached notes qualify as **'Soiled Banknotes'**.\n"
                "   * Walk into any commercial bank branch and exchange it across the counter for a **brand new crisp note at 100% full face value** free of charge."
            )

    def _handle_taped_notes(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🩹 இரண்டாக கிழிந்து செலோடேப் ஒட்டிய நோட்டு (Joined Notes Exchange)\n\n"
                "நோட்டு கிழிந்து டிரான்ஸ்பரன்ட் டேப் (Cello-Tape) ஒட்டியிருந்தால் கடைகளிலும் CDM மெஷின்களிலும் வாங்க மாட்டார்கள். **ஆனால் வங்கியில் முழு பணம் கிடைக்கும்!**\n\n"
                "1. **முக்கிய நிபந்தனை (Crucial Rule):**\n"
                "   * ஒட்டப்பட்ட இரண்டு துண்டுகளும் **ஒரே நோட்டின் பாகங்களாக இருக்க வேண்டும்** (இடது மற்றும் வலது பக்க சீரியல் நம்பர் ஒரே எண்ணாக இருக்க வேண்டும்).\n"
                "   * இரண்டு வெவ்வேறு நோட்டுகளின் துண்டுகளை ஒன்றாக ஒட்டியிருந்தால் வங்கி ஏற்காது.\n\n"
                "2. **வங்கிக் கவுண்டரில் மாற்றுவது எப்படி?**\n"
                "   * இரண்டு துண்டுகளும் பொருந்தி, நோட்டின் பரப்பளவு முழுமையாக இருந்தால் **100% முழு மதிப்பையும் வங்கிகள் கவுண்டரில் ரொக்கமாக தரும்!**\n"
                "   * வங்கி அதிகாரி நோட்டை வாங்க மறுத்தால், *'RBI Master Direction DCM(NE) No. G-2/08.07.18/2024-25'* விதியை மேற்கோள் காட்டுங்கள்."
            )
        else:
            return (
                "### 🩹 Cello-Taped Note Torn in Two Pieces (Joined Banknote Exchange)\n\n"
                "If a note was torn in two and joined with cellophane tape, retail counters and CDM machines may reject it, **but banks must exchange it for full value!**\n\n"
                "1. **Essential Prerequisite**:\n"
                "   * Both pieces must belong to the **same banknote** (the serial numbers on the left and right must match identically).\n"
                "   * Joining two different halves from separate notes is prohibited.\n\n"
                "2. **Bank Over-the-Counter Exchange**:\n"
                "   * If the joined pieces form the complete note area, banks are required under **RBI Master Direction DCM(NE) 2025** to replace it with fresh currency at **100% full face value** without fee."
            )

    def _handle_toy_money(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🤡 சில்லறையில் பொம்மை பணம் / Children Bank நோட்டு வந்துவிட்டதா? (Toy Note Scam)\n\n"
                "பஸ், காய்கறி சந்தை அல்லது இரவு நேரக் கடைகளில் சில்லறை வாங்கும்போது சில சமயங்களில் பொம்மை பணம் வந்து விடுகிறது. **இதை கவனியுங்கள்:**\n\n"
                "1. **எப்படி அடையாளம் காண்பது?**\n"
                "   * நோட்டின் மேற்பகுதியில் **'RESERVE BANK OF INDIA'** என்பதற்கு பதிலாக **'CHILDREN BANK OF INDIA'**, **'BHARTIYA BAL BANK'**, அல்லது **'FULL OF FUN'** என்று அச்சிடப்பட்டிருக்கும்.\n"
                "   * கவர்னர் கையொப்பத்திற்கு பதிலாக 'Santa Claus' அல்லது 'Director' என்று இருக்கும்.\n\n"
                "2. **சட்டரீதியான உண்மை:**\n"
                "   * இந்த நோட்டுகளுக்கு **0 பைசா மதிப்பு**. இவற்றை எந்த வங்கியிலும் மாற்ற முடியாது.\n\n"
                "3. **செய்யக்கூடாத தவறு:**\n"
                "   * 'எனக்கு நஷ்டமாகிவிட்டது' என்று தெரிந்தே அதை வேறு ஒரு கடையில் மாற்ற முயன்றால், **Bharatiya Nyaya Sanhita (BNS) 2023 Section 182 & Section 179** சட்டப்படி கள்ள நோட்டை புழக்கத்தில் விட்ட குற்றமாகும்!\n"
                "   * அந்த நோட்டை கிழித்து எறிந்து விடவும் அல்லது காவல் நிலையத்தில் ஒப்படைக்கவும்."
            )
        else:
            return (
                "### 🤡 Received 'Children Bank of India' or 'Full of Fun' Toy Money (Toy Note Scam)\n\n"
                "Toy/prop notes are sometimes slipped into change at fuel stations, transit counters, or crowded markets. **Here is what you need to know:**\n\n"
                "1. **Visual Inspection Signs**:\n"
                "   * Top Header: Printed with **'CHILDREN BANK OF INDIA'**, **'BHARTIYA BAL BANK'**, or **'FULL OF FUN'** instead of *'RESERVE BANK OF INDIA'*.\n"
                "   * Signatures: Signed by 'Santa Claus', 'Governor of Fun', or 'Director' instead of the RBI Governor.\n\n"
                "2. **Monetary Value**:\n"
                "   * These notes have **ZERO financial value** and cannot be redeemed or credited anywhere.\n\n"
                "3. **Legal Warning**:\n"
                "   * Attempting to spend or pass a toy note as real currency is a cognizable criminal offense under **BNS 2023 Section 182** (Documents resembling currency) and **Section 179** (Passing forged notes)."
            )

    def _handle_peeling_thread(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🪡 பச்சை பாதுகாப்பு கம்பி பிய்ந்து வருதல் / ஒட்டப்பட்ட ஸ்டிக்கர் (Thread Peeling)\n\n"
                "ஒரு நோட்டில் உள்ள பச்சை நிற கோடு (Security Thread) பிய்ந்து அல்லது உரிந்து வந்தால், **அது 99% போலி நோட்டாக இருக்க வாய்ப்புள்ளது!**\n\n"
                "1. **ஒரிஜினல் நோட்டின் ரகசியம் (RBI Standard):**\n"
                "   * அசல் ரூபாய் நோட்டுகளில் பாதுகாப்பு கம்பி காகிதக் கூழ் (Cotton pulp) தயாரிக்கும்போதே உள்ளுக்குள்ளேயே நெய்யப்படுகிறது (Woven directly inside the paper).\n"
                "   * எனவே அசல் நோட்டில் உள்ள கம்பியை விரல் நகத்தால் எளிதில் பிய்த்து எடுக்க முடியாது.\n\n"
                "2. **போலி நோட்டின் தந்திரம்:**\n"
                "   * கள்ள நோட்டு தயாரிப்பாளர்கள் சாதாரண போட்டோ பேப்பரில் பச்சை நிற பிளாஸ்டிக் ரிப்பன் அல்லது மெட்டாலிக் ஸ்டிக்கரை பசை போட்டு ஒட்டுவார்கள்.\n"
                "   * விரல் நகத்தால் சுரண்டினால் அந்த ஸ்டிக்கர் தோலுரிவது போல் உரிந்து வந்துவிடும்!\n\n"
                "👉 *உங்கள் நோட்டின் த்ரெட் உரிந்து வந்தால், உடனடியாக கஸ்டமரிடம் அதை வாங்க மறுத்துவிடுங்கள்!*"
            )
        else:
            return (
                "### 🪡 Peeling / Glued Security Thread Ribbon (Counterfeit Identification)\n\n"
                "If the green windowed security thread on a banknote peels off or feels like a pasted sticker, **it is almost certainly a counterfeit banknote!**\n\n"
                "1. **Genuine RBI Specification**:\n"
                "   * On genuine notes, the metallic windowed thread is woven directly into the 100% cotton rag paper pulp during manufacturing.\n"
                "   * It cannot be scraped or peeled off with fingernails without tearing the paper fibers.\n\n"
                "2. **Counterfeiter Trick**:\n"
                "   * Counterfeiters glue a metallic green plastic foil or ribbon onto photocopied bond paper.\n"
                "   * Scratching with a fingernail causes the ribbon to peel away cleanly from the paper base.\n\n"
                "👉 *If a thread peels off, decline the note immediately!*"
            )

    def _handle_bank_refusal(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🏛️ வங்கி கேஷியர் கிழிந்த/அழுக்கடைந்த நோட்டை மாற்ற மறுத்தால் என்ன செய்வது?\n\n"
                "வங்கிக்கு சென்று கிழிந்த அல்லது அழுக்கு நோட்டை மாற்றும்போது கேஷியர் *'இங்கெல்லாம் மாத்த முடியாது, அக்கவுண்ட் இருந்தா மட்டும் தான் போடுவோம்'* என்று மறுத்தால் **சட்டம் உங்கள் பக்கம் உள்ளது!**\n\n"
                "1. **RBI குடிமக்கள் சாசனம் (Citizen Charter Section 3):**\n"
                "   * ரிசர்வ் வங்கி விதிகளின்படி, இந்தியாவில் இயங்கும் அனைத்து வணிக வங்கிக் கிளைகளும் (SBI, Canara, Indian Bank, HDFC, ICICI, etc.) பொதுமக்களுக்கு **இலவசமாக நோட்டுகளை மாற்றித் தர சட்டப்படி கடமைப்பட்டுள்ளன**.\n"
                "   * அந்த வங்கியில் உங்களுக்கு சேமிப்பு கணக்கு (Savings Account) இருக்க வேண்டிய அவசியமே இல்லை!\n\n"
                "2. **நீங்கள் செய்ய வேண்டிய 3 படிகள்:**\n"
                "   * **படி 1:** வங்கியின் **Branch Manager (கிளை மேலாளர்)** அறைக்கு சென்று *'RBI Master Direction on Note Exchange Facility 2025-ன் படி கேஷியர் வாங்க மறுக்கிறார்'* என்று புகார் கூறுங்கள்.\n"
                "   * **படி 2:** வங்கியின் குறைதீர்க்கும் நோட்டீஸ்போர்டில் உள்ள **Nodal Officer** எண்ணுக்கு போன் செய்யுங்கள்.\n"
                "   * **படி 3:** அப்படியும் மறுத்தால், RBI-ன் அதிகாரப்பூர்வ **Banking Ombudsman Portal** ([cms.rbi.org.in](https://cms.rbi.org.in)) தளத்தில் ஆன்லைனில் கிளை குறியீட்டுடன் புகார் பதிவு செய்யுங்கள். வங்கி உங்களுக்கு இழப்பீடு வழங்க நேரிடும்!"
            )
        else:
            return (
                "### 🏛️ What If Bank Cashier Refuses to Exchange Soiled / Torn Notes?\n\n"
                "If a bank teller or cashier tells you *'We don't exchange soiled notes here'* or *'You need an account with us'*, **the law is on your side!**\n\n"
                "1. **RBI Citizen Charter Mandate**:\n"
                "   * Under the **RBI Master Direction on Clean Note Policy & Facility for Exchange of Notes**, ALL commercial bank branches (public & private) are legally bound to exchange soiled/mutilated notes for free.\n"
                "   * Having a bank account with that branch is **NOT required**.\n\n"
                "2. **3-Step Escalation Protocol**:\n"
                "   * **Step 1**: Meet the **Branch Manager** and quote the *RBI Master Direction on Note Exchange Facility*.\n"
                "   * **Step 2**: Call the bank's **Principal Nodal Officer** listed on the branch customer service board.\n"
                "   * **Step 3**: Lodge an online complaint on the official **RBI Banking Ombudsman Portal** ([cms.rbi.org.in](https://cms.rbi.org.in)). The bank can be penalized for service deficiency."
            )

    def _handle_duplicate_serial(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🪪 ஒரே சீரியல் நம்பரில் இரண்டு நோட்டுகள் இருந்தால் (Duplicate Serial Number)\n\n"
                "உங்கள் கையில் ஒரே எண் கொண்ட இரண்டு ரூபாய் நோட்டுகள் (எ.கா: இரண்டு ₹500 நோட்டுகளிலும் `4AB 123456`) இருந்தால், **கண்டிப்பாக அதில் ஒன்று அல்லது இரண்டுமே போலியாகும்!**\n\n"
                "1. **RBI Star Series விதிவிலக்கு (நட்சத்திர நோட்டு):**\n"
                "   * ரூபாய் நோட்டுகள் அச்சிடும்போது ஏதேனும் ஒரு நோட்டு தவறாக பிரிண்ட் ஆனால், அதற்கு மாற்றாக அதே எண்ணில் மாற்று நோட்டை RBI அச்சிடும்.\n"
                "   * ஆனால் அந்த மாற்று நோட்டின் எண்ணின் நடுவில் **நட்சத்திரக் குறியீடு (Star `*`)** இருக்கும் (எ.கா: `4AB * 123456`).\n\n"
                "2. **நட்சத்திரக் குறியீடு இல்லையெனில்:**\n"
                "   * இரண்டு நோட்டுகளிலும் ஸ்டார் குறியீடு இல்லாமல் ஒரே எண் இருந்தால், அது மிகப்பெரிய கள்ள நோட்டு மோசடியாகும் (High-Quality Counterfeit Clone).\n"
                "   * இரண்டு நோட்டுகளின் வாட்டர்மார்க் மற்றும் மகாத்மா காந்தியின் காலர் இன்டாக்லியோ பிரிண்ட்டை சரிபார்த்து, போலியானதை உடனடியாக வங்கியில் ஒப்படைத்து விடுங்கள்."
            )
        else:
            return (
                "### 🪪 Two Banknotes With the Exact Same Serial Number (Duplicate Serial Number)\n\n"
                "If you hold two banknotes with the identical serial number (e.g. both ₹500 notes say `4AB 123456`), **one or both are counterfeit!**\n\n"
                "1. **RBI Star (*) Series Exception**:\n"
                "   * When a defective banknote is detected at the printing press, RBI issues a replacement note with a **Star symbol (`*`)** in the number panel (e.g. `4AB * 123456`).\n"
                "   * These Star notes are 100% legal tender.\n\n"
                "2. **Clone Forgeries**:\n"
                "   * If neither note has a star and both carry identical prefixes and numerals, you are dealing with a counterfeit clone.\n"
                "   * Perform the 5-second collar scratch test and inspect the 3D watermark to identify the forgery."
            )

    def _handle_burnt_notes(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🪙 தீயில் கருகிய / ஆசிட் பட்ட நோட்டுகளை மாற்றுவது எப்படி? (Charred Notes)\n\n"
                "தீ விபத்து அல்லது ரசாயனம் பட்டு கருகிய நோட்டுகளை சாதாரண வங்கிக் கிளைகளின் கவுண்டர்களில் மாற்ற முடியாது.\n\n"
                "1. **சிறப்பு ஆய்வு (Special Adjudication):**\n"
                "   * இத்தகைய நோட்டுகளை ரிசர்வ் வங்கியின் **Issue Department (சென்னையில்: Fort Glacis, Rajaji Salai, Chennai)** நேரிலோ அல்லது பதிவுத் தபால் மூலமாகவோ அனுப்ப வேண்டும்.\n"
                "2. **விசாரணை:**\n"
                "   * தீ விபத்து தொடர்பான தீயணைப்புத் துறை அல்லது காவல் துறை அறிக்கை இருந்தால் அதனுடன் இணைக்க வேண்டும்.\n"
                "   * RBI நிபுணர்கள் ஆய்வகத்தில் பரிசோதித்து, நோட்டின் உண்மையான தன்மை உறுதியானால் உரிய தொகையை உங்கள் வங்கிக் கணக்கில் நேரடியாக வரவு வைப்பார்கள்."
            )
        else:
            return (
                "### 🪙 How to Exchange Burnt, Charred, or Acid-Damaged Notes\n\n"
                "Banknotes that are charred, burnt in fire, or disintegrated by corrosive chemicals cannot be exchanged across regular commercial bank counters.\n\n"
                "1. **Special Adjudication by RBI**:\n"
                "   * These notes must be submitted directly to the **Reserve Bank of India Issue Department** (e.g., Fort Glacis, Rajaji Salai, Chennai or your regional RBI office) in person or via insured registered post.\n\n"
                "2. **Forensic Examination**:\n"
                "   * RBI forensic specialists inspect the carbonized security threads and latent paper fibers in a dark laboratory. Once verified genuine, the refund is credited directly to your bank account."
            )

    def _handle_demonetized_notes(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🏷️ பழைய செல்லாத ₹500 & ₹1000 நோட்டுகள் வீட்டில் கிடைத்தால் என்ன செய்வது?\n\n"
                "பழைய அலமாரி அல்லது பழைய பர்ஸில் 2016-க்கு முந்தைய பழைய ₹500 அல்லது ₹1000 நோட்டுகள் இருந்தால் **கவனமாக இருங்கள்**:\n\n"
                "1. **இப்போது மாற்ற முடியுமா?**\n"
                "   * **இல்லை!** டிசம்பர் 30, 2016 உடன் வங்கிகளிலும், மார்ச் 31, 2017 உடன் ரிசர்வ் வங்கியிலும் பழைய நோட்டுகளை மாற்றும் காலக்கெடு முற்றிலும் முடிந்துவிட்டது.\n"
                "2. **சட்டரீதியான எச்சரிக்கை (Specified Bank Notes Act 2017):**\n"
                "   * பழைய செல்லாத ரூபாய் நோட்டுகளை 10-க்கும் மேல் வீட்டில் வைத்திருப்பது **சட்டப்படி தண்டனைக்குரிய குற்றமாகும்**.\n"
                "   * இவ்வாறு வைத்திருப்பது கண்டுபிடிக்கப்பட்டால் குறைந்தபட்சம் **₹10,000 அல்லது நோட்டுகளின் மதிப்பில் 5 மடங்கு அபராதம்** விதிக்க நீதிமன்றத்திற்கு அதிகாரம் உண்டு."
            )
        else:
            return (
                "### 🏷️ Found Old Demonetized ₹500 / ₹1000 Notes at Home? (Legal Status)\n\n"
                "If you discover pre-2016 demonetized ₹500 or ₹1000 banknotes in old cupboards or storage:\n\n"
                "1. **Can They Be Exchanged Today?**:\n"
                "   * **NO**. The exchange window closed on December 30, 2016 for banks and March 31, 2017 for the Reserve Bank of India.\n\n"
                "2. **Legal Penalty (Specified Bank Notes Act 2017)**:\n"
                "   * Possessing more than 10 pieces of demonetized currency is an illegal offense in India.\n"
                "   * Possession attracts a minimum court fine of **₹10,000 or 5 times the face value** of the banknotes."
            )

    def _handle_serial_number_validator(self, text: str, is_tamil: bool) -> str:
        clean = text.upper().replace(" ", "")
        m = re.search(r'([0-9][A-Z]{2}|\d[A-Z]|\d{2}[A-Z])([\*]?)([0-9]{6})', clean)
        if m:
            prefix, star, number = m.group(1), m.group(2), m.group(3)
            is_star = bool(star)

            if is_tamil:
                reply = (
                    f"### 🔢 நேரடி சீரியல் எண் சரிபார்ப்பு (Serial Number Live Audit)\n\n"
                    f"- **முன்னொட்டு (Prefix)**: `{prefix}` (3-Character Alphanumeric Code)\n"
                    f"- **நட்சத்திரக் குறியீடு (Star Series)**: `{'ஆம் (Star Replacement Note)' if is_star else 'இல்லை (Normal Series)'}`\n"
                    f"- **வரிசை எண் (6-Digit Sequential)**: `{number}`\n\n"
                    f"#### RBI உண்மைத்தன்மை விதிகள்:\n"
                    f"1. **எண் எழுத்துரு வளர்ச்சி (Ascending Font Size)**: ஒரிஜினல் நோட்டில் முதல் எண் சிறியதாகவும், அடுத்தடுத்த எண்கள் படிப்படியாக பெரிதாகவும் இருக்கும்.\n"
                    f"2. **ஃப்ளோரசன்ட் மை (Fluorescent Magnetic Ink)**: புற ஊதா கதிரில் (UV Light) இந்த சீரியல் எண் பிரகாசமான **மஞ்சள்/பச்சை** நிறத்தில் ஒளிர வேண்டும்.\n"
                )
                if is_star:
                    reply += "3. ⭐ **நட்சத்திர நோட்டு**: அச்சிடும்போது சேதமடைந்த நோட்டுக்கு பதிலாக RBI வெளியிட்ட அதிகாரப்பூர்வ மாற்று நோட்டாகும் (100% Genuine)!"
                else:
                    reply += "3. **இரண்டு நோட்டு பரிசோதனை**: உங்கள் கையில் இதே எண் கொண்ட மற்றொரு நோட்டு இருந்தால் (ஸ்டார் இல்லாமல்), ஒன்று அல்லது இரண்டும் கட்டாயம் போலி!"
                return reply
            else:
                reply = (
                    f"### 🔢 Banknote Serial Number Live Audit\n\n"
                    f"- **Prefix**: `{prefix}` (3-Character Alphanumeric Group)\n"
                    f"- **Star Series**: `{'YES (Official RBI Replacement Note)' if is_star else 'NO (Standard Production Series)'}`\n"
                    f"- **Sequential Digits**: `{number}`\n\n"
                    f"#### RBI Authenticity Indicators:\n"
                    f"1. **Ascending Font Size**: Genuine numerals increase gradually in size from left to right. Flat uniform font indicates desktop counterfeit.\n"
                    f"2. **Fluorescent Magnetic Pigment**: Under UV light (365nm), genuine serial numerals glow in vibrant yellow-green.\n"
                )
                if is_star:
                    reply += "3. ⭐ **Star Note Note**: This note is an official RBI replacement for a press-damaged specimen and is 100% genuine legal tender."
                else:
                    reply += "3. **Twin Note Check**: If you hold another note with this exact number without a star, at least one is a counterfeit clone."
                return reply

        return "Please provide a valid Indian currency serial number (e.g. '4AB 123456' or '3AA*782910')."

    def _handle_photo_diagnostic(self, context: dict, lower: str, is_tamil: bool) -> str:
        score = context.get("composite_score", context.get("composite_authenticity_score", 0.0))

        if is_tamil:
            return (
                f"### 🔍 உங்கள் நோட்டின் போட்டோ ஏன் குறைவான ஸ்கோர் ({score:.1f}%) பெற்றது? (Live Diagnostic)\n\n"
                "மொபைல் கேமராவில் போட்டோ எடுக்கும்போது உண்மையான அசல் நோட்டும் கூட போலியாக தெரிய 3 முக்கிய காரணங்கள் உள்ளன:\n\n"
                "1. **நிழல் மற்றும் ஃப்ளாஷ் வெளிச்சம் (Lighting & Glare):**\n"
                "   * கேமரா ஃப்ளாஷ் அடித்து எடுக்கும்போது, பாதுகாப்பு கம்பியின் பச்சை-நீல நிறமாற்றம் கேமராவில் தெரியாமல் மறைந்துவிடும். சாதாரண அறை வெளிச்சத்தில் ஃப்ளாஷ் இல்லாமல் எடுக்கவும்.\n"
                "2. **மேஜை பின்னணி மற்றும் கோணம் (Tilted Angle & Background):**\n"
                "   * நோட்டை கோணலாக (tilted) எடுக்கும்போது கேமரா சென்சார் அதன் மில்லிமீட்டர் அளவை தவறாக கணிக்கலாம். நோட்டுக்கு நேராக மேலே 90 டிகிரியில் கேமராவை பிடித்து எடுக்கவும்.\n"
                "3. **முன்பக்கமா அல்லது பின்பக்கமா? (Front vs Reverse Side):**\n"
                "   * மகாத்மா காந்தி படம் மற்றும் பச்சை கம்பியானது நோட்டின் **முன்பக்கத்தில் (Front)** மட்டுமே இருக்கும். பின்பக்கத்தை ஸ்கேன் செய்தால் ஸ்கோர் குறையும்.\n\n"
                "💡 **உடனடி தீர்வு:** நோட்டை ஒரு வெள்ளை தாள் மீது சமமாக வைத்து, மொபைல் கேமராவை மேலே நேராக பிடித்து போட்டோ எடுத்து மீண்டும் சரிபாருங்கள்!"
            )
        else:
            return (
                f"### 🔍 Why Did Your Banknote Photo Score Low ({score:.1f}%)? (Camera Diagnostic)\n\n"
                "When capturing banknotes with a smartphone camera, even genuine notes can register false suspicion due to 3 physical optical factors:\n\n"
                "1. **Flash Glare on Security Thread**:\n"
                "   * Direct smartphone flash reflections create an overexposed white highlight over the metallic thread, washing out its green-to-blue color shift. Capture under soft ambient room lighting without flash.\n"
                "2. **Skewed Perspective & Surface Background**:\n"
                "   * Angled photos distort the note's rectified aspect ratio. Place the note flat on a plain dark surface and hold the phone parallel at 90° directly overhead.\n"
                "3. **Reverse (Back) Side Uploaded**:\n"
                "   * The Mahatma Gandhi portrait and color-shift thread exist only on the **obverse (front)** side. Scanning the reverse side will result in missing security feature flags.\n\n"
                "💡 **Actionable Fix**: Retake the photo top-down under even lighting and rescan!"
            )

    def _handle_real_time_problems_directory(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🚨 அன்றாட நிஜ வாழ்க்கை பிரச்சனைகள் தீர்வு பட்டியல் (Real-World Banknote Problems)\n\n"
                "மக்கள் தினமும் சந்திக்கும் முக்கியமான 10 பிரச்சனைகளுக்கான உடனடி தீர்வுகள் இதோ. உங்கள் பிரச்சனை எதுவோ அதை தட்டச்சு செய்யுங்கள்:\n\n"
                "1. 🖊️ **பேனா கிறுக்கல் நோட்டு செல்லுமா?** -> Type *'pen mark'*\n"
                "2. 🌊 **வாஷிங் மெஷினில் துவைக்கப்பட்ட நோட்டை மாற்றுவது?** -> Type *'washing machine'*\n"
                "3. 🩹 **செலோடேப் ஒட்டிய நோட்டை வங்கியில் மாற்ற முடியுமா?** -> Type *'tape note'*\n"
                "4. 🧮 **கிழிந்த நோட்டு ரீபண்ட் கணக்கீடு (நேரடி ₹ கணக்கு)** -> Type *'500 note 60%'*\n"
                "5. 🤡 **Children Bank பொம்மை பணம் சில்லறையில் வந்தால்?** -> Type *'children bank'*\n"
                "6. 🏛️ **வங்கி கேஷியர் கிழிந்த நோட்டை மாற்ற மறுத்தால்?** -> Type *'bank refuse'*\n"
                "7. 🚨 **போலி நோட்டு வந்தால் யாரிடம் புகார் செய்வது?** -> Type *'complaint'*\n"
                "8. 🪡 **பச்சை கம்பி / Security Thread பிய்ந்து வந்தால்?** -> Type *'thread peeling'*\n"
                "9. 🪪 **ஒரே சீரியல் நம்பரில் 2 நோட்டுகள் இருந்தால்?** -> Type *'duplicate serial'*\n"
                "10. 🏷️ **பழைய செல்லாத ₹500 & ₹1000 நோட்டுகள் வீட்டில் கிடைத்தால்?** -> Type *'old 500 note'*"
            )
        else:
            return (
                "### 🚨 Real-World Currency Problems Directory (Instant Solutions)\n\n"
                "Select or type any real-world situation below to get the official actionable solution:\n\n"
                "1. 🖊️ **Is a pen-written note legal tender?** -> Type *'pen mark'*\n"
                "2. 🌊 **How to exchange a note washed in washing machine?** -> Type *'washing machine'*\n"
                "3. 🩹 **Can I exchange a cello-taped note in bank?** -> Type *'tape note'*\n"
                "4. 🧮 **Live Torn Note Refund Calculator** -> Type *'500 note 60%'*\n"
                "5. 🤡 **Received a Children Bank toy note in change?** -> Type *'children bank'*\n"
                "6. 🏛️ **Bank cashier refuses to exchange soiled note?** -> Type *'bank refuse'*\n"
                "7. 🚨 **Whom and where to complain if fake note received?** -> Type *'complaint'*\n"
                "8. 🪡 **Security thread foil peeling off?** -> Type *'thread peeling'*\n"
                "9. 🪪 **Two notes with the exact same serial number?** -> Type *'duplicate serial'*\n"
                "10. 🏷️ **Found old demonetized ₹500 / ₹1000 notes?** -> Type *'old 500 note'*"
            )

    def _handle_shopkeeper_counter_test(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🏪 5-நொடி கல்லாப்பெட்டி சோதனை (5-Second Retail Counter Test)\n\n"
                "கடை, பெட்ரோல் பங்க் அல்லது கல்லாப்பெட்டியில் மெஷின் இல்லாமல் **5 நொடியில் போலி நோட்டை கண்டுபிடிக்க 3 எளிய வழிகள்**:\n\n"
                "1. **Collar Scratch Test (நக உரசும் சோதனை — 2 நொடி):**\n"
                "   * மகாத்மா காந்தியின் சட்டை காலர் (Collar) மற்றும் ₹500 எண்ணின் மீது உங்கள் கட்டை விரல் நகத்தால் லேசாக உரசிப் பாருங்கள்.\n"
                "   * **ஒரிஜினல்:** சொரசொரப்பான raised ink (Intaglio printing) உங்கள் நகத்தில் தெளிவாக உணர முடியும்.\n"
                "   * **போலி:** சாதாரண ஜெராக்ஸ் அல்லது பிரிண்டர் பேப்பர் போல முற்றிலும் வழுவழுப்பாக (smooth) இருக்கும்.\n\n"
                "2. **45° Tilt Test (பச்சை கோடு நிறமாற்றம் — 2 நொடி):**\n"
                "   * நோட்டை உங்கள் கண் மட்டத்திலிருந்து 45 டிகிரி சாய்த்துப் பாருங்கள்.\n"
                "   * **ஒரிஜினல்:** பச்சை நிற Security Thread **அடர் நீலமாக (Green to Cerulean Blue)** நிறம் மாறும்.\n"
                "   * **போலி:** கலர் மாறாது, வெறும் பச்சை கலர் மை அல்லது ஸ்டிக்கர் மட்டுமே இருக்கும்.\n\n"
                "3. **Light Flip Test (வெளிச்சத்தில் ஒரு நொடி — 1 நொடி):**\n"
                "   * லைட்டை நோக்கி நோட்டை பிடித்தால், இடதுபுற வெள்ளை பகுதியில் **காந்திஜி முகம் + ₹500 ஒளிவட்டம்** முப்பரிமாணமாக (3D) தெரிய வேண்டும்.\n\n"
                "👉 *இந்த 3 சோதனைகளில் 1 கூட பொருந்தவில்லை என்றால் அந்த நோட்டை வாங்காதீர்கள்!*"
            )
        else:
            return (
                "### 🏪 5-Second Retail Cash Counter Test (No Machine Required)\n\n"
                "Verify banknotes in 5 seconds at busy retail counters or cash desks using these 3 tactile & optical steps:\n\n"
                "1. **Collar Scratch Test (Tactile Intaglio — 2 Seconds)**:\n"
                "   * Scratch Mahatma Gandhi's portrait collar and the denomination numeral with your thumbnail.\n"
                "   * **Genuine**: Noticeable rough raised relief printing (Intaglio ink).\n"
                "   * **Counterfeit**: Completely smooth flat paper like normal printer paper.\n\n"
                "2. **45° Tilt Test (Color-Shift Thread — 2 Seconds)**:\n"
                "   * Tilt the banknote at a 45° angle under ambient ceiling light.\n"
                "   * **Genuine**: Security thread dynamically shifts from **Pure Green to Cerulean Blue**.\n"
                "   * **Counterfeit**: Fixed green ink with zero optical color transformation.\n\n"
                "3. **Light Flip Test (3D Watermark — 1 Second)**:\n"
                "   * Hold the note up against ambient light.\n"
                "   * **Genuine**: Multi-tonal Mahatma Gandhi portrait + ₹500 watermark in the blank window."
            )

    def _handle_atm_fake_note_incident(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🏧 ATM-ல் போலி நோட்டு வந்தால் உடனடியாக செய்ய வேண்டியவை (RBI 2025)\n\n"
                "ATM மெஷினில் பணம் எடுக்கும்போது கள்ள நோட்டு வந்தால் **பயப்படாமல் இந்த 4 படிகளை செய்யுங்கள்**:\n\n"
                "1. **ATM பூத்தை விட்டு வெளியேறாதீர்கள் (Crucial Step):**\n"
                "   * உடனடியாக அந்த நோட்டை ATM அறையில் உள்ள **CCTV கேமராவுக்கு முன்னால்** இரண்டு பக்கமும் தெளிவாக தெரியும்படி 5 வினாடிகள் தூக்கிக் காட்டுங்கள்.\n"
                "   * உங்கள் செல்போனிலும் CCTV கேமரா நோட்டை படம்பிடிப்பதை ஒரு வீடியோ/போட்டோ எடுத்து வையுங்கள்.\n\n"
                "2. **ATM Transaction Receipt-ஐ எடுங்கள்:**\n"
                "   * ஏடிஎம் வழங்கிய ரசீதில் Date, Time, ATM ID, Card Last 4 Digits இருக்கும். இது மிக முக்கிய ஆதாரம்.\n\n"
                "3. **வங்கி மேலாளரிடம் புகார் (Within 24 Hours):**\n"
                "   * எந்த வங்கியின் ATM-மோ அந்த வங்கி கிளைக்கு சென்று **RBI Master Direction 2025 Annex-III** படிவத்தை கேட்டு நிரப்பி நோட்டை சமர்ப்பியுங்கள்.\n\n"
                "4. **இழப்பீடு & ரீபண்ட் (Bank Compensation):**\n"
                "   * RBI விதிமுறைப்படி, ஏடிஎம்-ல் பணம் நிரப்பிய ஏஜென்சி (Cash Loading Agency) லெட்ஜர் மற்றும் CCTV பதிவு சரிபார்க்கப்பட்டு, தவறு ஏடிஎம் மூலமாக நடந்தது உறுதியானால் **வங்கி உங்கள் கணக்கில் முழுப் பணத்தையும் ரீபண்ட் செய்யும்!**"
            )
        else:
            return (
                "### 🏧 ATM Dispensed A Counterfeit Banknote? 4-Step Action Protocol (RBI 2025)\n\n"
                "If an ATM machine dispenses a counterfeit or suspicious note, follow this immediate protocol:\n\n"
                "1. **Do NOT Leave the ATM Booth (Crucial Step)**:\n"
                "   * Hold the banknote directly in front of the **ATM room's CCTV camera** displaying both front and back sides for 5 seconds.\n"
                "   * Capture a photo/video on your phone recording yourself holding the note in front of the ATM machine and camera.\n\n"
                "2. **Preserve the ATM Transaction Receipt**:\n"
                "   * Ensure you collect the transaction slip. It contains the Transaction ID, ATM Machine ID, Timestamp, and Card Last 4 Digits.\n\n"
                "3. **File Claim with Bank (Within 24 Hours)**:\n"
                "   * Visit the bank branch operating the ATM and request **RBI Master Direction Annex-III Form** to lodge a formal counterfeit claim.\n\n"
                "4. **Full Compensation & Credit**:\n"
                "   * The bank audits the Cash Loading Agency cassette logs and CCTV footage. Once corroborated, **the bank credits the full face value back to your account**."
            )

    def _handle_cdm_machine_rejection(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🏦 Cash Deposit Machine (CDM) நோட்டை திருப்பித் தர 4 காரணங்கள்\n\n"
                "டெபாசிட் மெஷின் உங்கள் ₹500 நோட்டை மீண்டும் மீண்டும் நிராகரித்தால், அது போலியாக இருக்க வேண்டிய கட்டாயம் இல்லை! **இந்த 4 விஷயங்களை சரிபாருங்கள்**:\n\n"
                "1. **மடிந்த மூலைகள் (Dog-Ears / Folded Corners):**\n"
                "   * மெஷினின் ஆப்டிகல் சென்சார் நோட்டின் 4 மூலைகளையும் ஸ்கேன் செய்யும் (150 × 66 mm). நோட்டின் மூலை மடிந்திருந்தால் உடனடியாக திருப்பித் தந்துவிடும். விரலால் நேராக்கி உள்ளே வையுங்கள்.\n\n"
                "2. **செலோடேப் அல்லது ஸ்டேப்ளர் துளைகள் (Tape / Staple Pins):**\n"
                "   * சிறிய செலோடேப் ஒட்டியிருந்தாலும் தடிமன் மாறுபடுவதால் மெஷின் பாதுகாப்பு கருதி நிராகரிக்கும்.\n\n"
                "3. **அழுக்கு அல்லது எண்ணெய் கறை (Soiled Edges):**\n"
                "   * விளிம்புகளில் அழுக்கு இருந்தால் வலது/இடது மார்ஜினில் உள்ள Bleed lines சென்சாருக்கு தெரியாது.\n\n"
                "4. **மேக்னடிக் மை தேய்மானம் (Magnetic Ink Fading):**\n"
                "   * பழைய நோட்டுகளில் சீரியல் எண்ணில் உள்ள காந்த மை (Magnetic Ink) தேய்ந்து போயிருக்கலாம்.\n\n"
                "💡 **தீர்வு:** இந்த நோட்டுகளை CDM ஏற்காவிட்டாலும், வங்கிக் கவுண்டரில் கொடுத்து நேரடியாக உங்கள் கணக்கில் எந்த பிடித்தமும் இன்றி டெபாசிட் செய்து கொள்ளலாம்!"
            )
        else:
            return (
                "### 🏦 Cash Deposit Machine (CDM / Recycler) Rejections: 4 Causes & Remedies\n\n"
                "If an automated CDM repeatedly spits out your note, it does NOT necessarily mean it is fake. Check these 4 physical factors:\n\n"
                "1. **Dog-Eared / Folded Corners**:\n"
                "   * The optical sensor scans for full geometric dimensions (150 × 66 mm). A folded corner triggers dimensional failure. Flatten corners and reinsert.\n\n"
                "2. **Cellophane Tape / Stapler Marks**:\n"
                "   * Ultrasonic sensors measure paper caliper thickness. Even transparent tape trips the thickness anomaly threshold.\n\n"
                "3. **Soiled Margins / Faded Bleed Lines**:\n"
                "   * Grease or dirt along margins prevents edge sensors from verifying the tactile bleed line patterns.\n\n"
                "4. **Magnetic Ink Wear**:\n"
                "   * Circulated notes may suffer magnetic signal loss along serial numerals.\n\n"
                "💡 **Remedy**: Take these notes directly to the bank teller counter to deposit without any deduction or penalty."
            )

    def _handle_soiled_torn_note_rules(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 💵 கிழிந்த / அழுக்கடைந்த நோட்டுகளை மாற்றுவது எப்படி? (RBI Note Refund Rules)\n\n"
                "கிழிந்த நோட்டுகள் இருந்தால் கவலைப்பட வேண்டாம்; எந்த ஒரு பொதுத்துறை/தனியார் வங்கி கிளையிலும் நேரடியாக மாற்றிக் கொள்ளலாம் (அந்த வங்கியில் அக்கவுண்ட் இருக்க வேண்டிய அவசியமில்லை!):\n\n"
                "| நோட்டின் நிலை | கிடைக்கும் ரீபண்ட் | RBI விதிமுறை நிபந்தனை |\n"
                "| :--- | :--- | :--- |\n"
                "| **80%-க்கு மேல் முழுமையாக இருந்தால்** | **100% முழு பணம்** | நோட்டின் மிக முக்கிய பகுதிகள் (எண், காந்தி முகம், கையொப்பம்) சேதமடையாமல் இருக்க வேண்டும். |\n"
                "| **40% முதல் 80% வரை இருந்தால்** | **50% பாதி பணம்** | ₹50, ₹100, ₹200, ₹500 நோட்டுகளுக்கு பரப்பளவு 40% முதல் 80% இருந்தால் பாதி மதிப்பு கிடைக்கும். |\n"
                "| **40%-க்கு குறைவாக இருந்தால்** | **0% பணம் கிடைக்காது** | வங்கி நிராகரிக்கும்; RBI Issue Department-க்கு விசேஷ ஆய்வுக்கு அனுப்பலாம். |\n\n"
                "📌 **முக்கிய குறிப்பு:** நோட்டில் அரசியல் வாசகங்கள், மத ரீதியான முத்திரைகள் அல்லது எண்ணற்ற துண்டுகளாக ஒட்டப்பட்டிருந்தால் வங்கி ஏற்க மறுக்கலாம்."
            )
        else:
            return (
                "### 💵 RBI Note Refund Rules: Soiled, Mutilated & Torn Banknotes\n\n"
                "All commercial bank branches are mandated to exchange damaged currency over the counter for any citizen without requiring a bank account:\n\n"
                "| Remaining Surface Area | Refund Entitlement | RBI Criteria & Rules |\n"
                "| :--- | :--- | :--- |\n"
                "| **Area >= 80% Intact** | **100% Full Refund** | Essential features (number panel, watermark, Governor signature) legible. |\n"
                "| **40% to 80% Intact** | **50% Half Refund** | For ₹50, ₹100, ₹200, ₹500 denominations, area between 40%–80% yields 50% value. |\n"
                "| **Area < 40% Intact** | **0% Rejected** | Rejected across counters; requires special adjudication at RBI Issue Department. |\n\n"
                "📌 **Exclusions**: Banknotes carrying political slogans, religious stamps, or deliberately cut fragments are non-refundable."
            )

    def _handle_police_bns_protection(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### ⚖️ கள்ள நோட்டு கையில் இருந்தால் கைது செய்யப்படுவீர்களா? (BNS 2023 சட்ட பாதுகாப்பு)\n\n"
                "பொதுமக்கள் பலருக்கும் இருக்கும் மிகப்பெரிய பயம்: *'என் கையில் போலி நோட்டு இருந்தால் போலீஸ் என்னை பிடிக்குமா?'*\n\n"
                "#### சட்ட விளக்கம் (Bharatiya Nyaya Sanhita 2023 Section 178–182):\n"
                "1. **அப்பாவி மக்களுக்கு பாதுகாப்பு (No Criminal Intent / Mens Rea):**\n"
                "   * ஒரு கடையிலோ அல்லது வழியிலோ யாரோ தெரியாமல் உங்களுக்கு போலி நோட்டு கொடுத்துவிட்டால், **நீங்கள் குற்றவாளி அல்ல!**\n"
                "   * **BNS Section 179** சட்டப்படி, நோட்டு போலி என்று *அறிந்து கொண்டே (having reason to believe or knowing it to be counterfeit)* புழக்கத்தில் விட்டால்தான் குற்றம்.\n\n"
                "2. **நீங்கள் செய்ய வேண்டியது:**\n"
                "   * பயப்படாமல் அந்த நோட்டை அருகில் உள்ள வங்கியில் ஒப்படைத்து விடுங்கள். வங்கி அதற்கு **Annex-I ரசீது** தரும்.\n"
                "   * ஒரே பரிவர்த்தனையில் 4 நோட்டு வரை இருந்தால் போலீஸ் எஃப்.ஐ.ஆர் பதிவு செய்ய மாட்டார்கள்; வங்கி மாதாந்திர அறிக்கை மட்டுமே அனுப்பும்.\n\n"
                "3. **செய்யக்கூடாத தவறு:**\n"
                "   * 'எனக்கு நஷ்டமாகிவிடும்' என்று தெரிந்தே அதை இன்னொரு கடையில் மாற்ற முயன்றால், **Section 179 BNS கீழ் 10 ஆண்டுகள் வரை சிறை + அபராதம்** விதிக்கப்படலாம்!"
            )
        else:
            return (
                "### ⚖️ Will Police Arrest You If You Hold A Fake Note? (BNS 2023 Legal Shield)\n\n"
                "A major citizen concern is: *'If I have a counterfeit note, will police arrest me?'*\n\n"
                "#### Statutory Immunity (Bharatiya Nyaya Sanhita 2023 Sections 178–182):\n"
                "1. **Innocent Handlers Protected (*No Mens Rea*)**:\n"
                "   * If you innocently received a counterfeit banknote in normal retail transactions or change, **you are a VICTIM, not a criminal**.\n"
                "   * Under **Section 179 BNS 2023**, the offense requires fraudulent intent—passing or using the note *'knowing or having reason to believe the same to be counterfeit'*.\n\n"
                "2. **Safe Surrender Protocol**:\n"
                "   * Hand over the note to any commercial bank branch. The bank will issue a stamped **Form Annex-I receipt** certifying you as an innocent presenter.\n"
                "   * Up to 4 counterfeit notes in a single deposit do not trigger an individual police FIR.\n\n"
                "3. **What NOT To Do**:\n"
                "   * Knowingly re-circulating or trying to pass the fake note to a shopkeeper or fuel pump constitutes an offense under **BNS Section 179** punishable with up to 10 years imprisonment + fine."
            )

    def _handle_phone_torch_test(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🔦 இரவு நேரம் & மொபைல் டார்ச்சில் 3 நொடி சோதனை (Night Quick Test)\n\n"
                "பெட்ரோல் பங்க், ஆட்டோ அல்லது இரவு நேரக் கடைகளில் போலி நோட்டை **செல்போன் டார்ச் வெளிச்சத்தில் சோதிக்கும் முறை**:\n\n"
                "1. **See-Through Register (பூ வடிவ எண் சோதனை):**\n"
                "   * நோட்டின் இடது ஓரத்தில் பூ போன்ற டிசைன் இருக்கும். அதன் பின்பக்கம் மொபைல் டார்ச்சை வையுங்கள்.\n"
                "   * **ஒரிஜினல்:** முன்பக்கமும் பின்பக்கமும் இணைந்து **500** என்ற எண் அச்சு பிசகாமல் துல்லியமாக தெரியும்.\n"
                "   * **போலி:** முன்பக்கமும் பின்பக்கமும் 1-2 மில்லிமீட்டர் விலகி அசிங்கமாக இருக்கும்.\n\n"
                "2. **Continuous Solid Thread (தொடர் கருப்புக் கோடு):**\n"
                "   * சாதாரண வெளிச்சத்தில் விட்டுவிட்டு தெரியும் பச்சை கோடு, போன் டார்ச் வெளிச்சத்தில் **ஒரே தொடர்ச்சியான அடர்ந்த கருப்பு கம்பியாக** மாற வேண்டும்.\n\n"
                "3. **3D Watermark:**\n"
                "   * டார்ச் வெளிச்சத்தை காந்திஜி வாட்டர்மார்க் பகுதியில் வைத்தால் முகம் தெளிவாக ஒளிவீசும்."
            )
        else:
            return (
                "### 🔦 Night Quick Test: 3-Second Smartphone Flashlight Verification\n\n"
                "At petrol pumps, auto stands, or poorly lit markets, inspect banknotes using your phone's flashlight:\n\n"
                "1. **See-Through Register Alignment**:\n"
                "   * Place your phone torch against the floral pattern on the left margin.\n"
                "   * **Genuine**: The front and back printing combine perfectly to form the crisp numeral **500**.\n"
                "   * **Counterfeit**: Misaligned by 1–2 millimeters, forming blurry overlapping numbers.\n\n"
                "2. **Continuous Dark Metallic Wire**:\n"
                "   * Under direct light, the dashed windowed thread looks broken. Under backlight transmission, it must become **one unbroken solid dark line**.\n\n"
                "3. **3D Multi-Tonal Watermark**:\n"
                "   * Backlighting exposes the high-contrast Mahatma Gandhi portrait and internal multidirectional shading."
            )

    def _handle_polite_decline_script(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🤝 கஸ்டமரிடம் சண்டை வராமல் போலி நோட்டை மறுக்கும் முறை (Retailer Script)\n\n"
                "ஒரு வாடிக்கையாளர் போலி நோட்டை கொடுக்கும்போது, அவரை அவமானப்படுத்தாமல் அல்லது சண்டை வராமல் நிராகரிக்க **இந்த வார்த்தைகளை பயன்படுத்துங்கள்**:\n\n"
                "🗣️ **தமிழ் ஸ்கிரிப்ட் (Shopkeeper Dialogue):**\n"
                "*\"சார், மன்னிக்கணும்... இந்த ₹500 நோட்ல செக்யூரிட்டி த்ரெட் கலர் மாற மாட்டேங்குது. நைட்டு நாங்க கேஷ் டெபாசிட் மெஷின்ல போடும்போது மெஷின் எடுத்துக்காது. உங்களுக்கு வேற நல்ல நோட் இருந்தா கொடுங்க, இல்லன்னா Google Pay / PhonePe பண்ணிடுங்க ப்ளீஸ்.\"*\n\n"
                "💡 **பயன்:** கஸ்டமரை குற்றவாளி என்று நேரடியாக சொல்லாமல், மெஷின்/வங்கி விதியை காரணம் காட்டுவதால் சண்டை வராது!"
            )
        else:
            return (
                "### 🤝 Cashier Polite Decline Script (De-escalating Suspect Banknote Disputes)\n\n"
                "When a customer tenders a suspect note, use this polite script to refuse it without causing arguments or public humiliation:\n\n"
                "🗣️ **Cashier English Dialogue**:\n"
                "*\"Sir/Madam, excuse me, the security color-shift thread on this note isn't responding, and our bank's automated cash deposit machine rejects these notes at the end of the day. Could you please give me another note or use UPI / card? Thank you for understanding!\"*\n\n"
                "💡 **Why This Works**: It places the cause on automated banking machines rather than accusing the customer of a crime, preventing counter confrontation."
            )

    def _handle_dimensions(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 📐 Banknote Dimension & Geometry Prediction Engine\n\n"
                "நீங்கள் upload செய்யும் நோட்டில் camera sensor ratio (4:3, 16:9), மேஜை பின்னணி அல்லது கோணங்கள் இருந்தாலும், **CurrencyGuard AI** தானாகவே அளந்து உண்மையான physical dimensions-ஐ கணித்துவிடும்!\n\n"
                "#### 🔍 How AI Predicts Dimensions:\n"
                "1. **Auto-Boundary Extraction:** Canny contour மற்றும் edge profiling மூலம் மேஜையை நீக்கி நோட்டை மட்டும் எடுக்கிறது.\n"
                "2. **Physical Millimeter Prediction ($W_{mm} \\times H_{mm}$):** RBI-ன் உயர அளவுடன் (66mm/63mm) ஒப்பிட்டு மில்லிமீட்டரில் கணிக்கிறது (எ.கா. **150.0 × 66.0 mm**).\n"
                "3. **7-Denomination Ranking:** கணிக்கப்பட்ட அளவை 7 நோட்டுகளுடன் ஒப்பிட்டு மேட்ச் தருகிறது:\n"
                "   * **₹2000**: 166 × 66 mm | **₹500**: 150 × 66 mm | **₹200**: 146 × 66 mm\n"
                "   * **₹100**: 142 × 66 mm | **₹50**: 135 × 66 mm | **₹20**: 129 × 63 mm | **₹10**: 123 × 63 mm\n\n"
                "💡 **Tip:** Scanner முடிவுகளில் **'Banknote Dimension & Physical Geometry Prediction'** கார்டில் உங்கள் நோட்டின் துல்லியமான அளவை பார்க்கலாம்!"
            )
        else:
            return (
                "### 📐 Banknote Physical Dimension & Geometry Prediction Engine\n\n"
                "Even with smartphone camera sensor aspect ratios (4:3, 16:9) or angled perspectives, **CurrencyGuard AI** extracts the true physical millimeters ($W_{mm} \\times H_{mm}$) via automatic contour rectification:\n\n"
                "#### 🔍 Forensic Measurement Pipeline:\n"
                "1. **Perspective Rectification**: Homography transformation rectifies tilted camera angles to a flat perpendicular plane.\n"
                "2. **Millimeter Calibration**: Calibrated against official RBI heights (66 mm / 63 mm).\n"
                "3. **Official Denomination Geometries**:\n"
                "   * **₹2000**: 166 × 66 mm (Ratio: 2.52)\n"
                "   * **₹500**: 150 × 66 mm (Ratio: 2.27)\n"
                "   * **₹200**: 146 × 66 mm (Ratio: 2.21)\n"
                "   * **₹100**: 142 × 66 mm (Ratio: 2.15)\n"
                "   * **₹50**: 135 × 66 mm (Ratio: 2.05)\n"
                "   * **₹20**: 129 × 63 mm (Ratio: 2.05)\n"
                "   * **₹10**: 123 × 63 mm (Ratio: 1.95)"
            )

    def _handle_low_score(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 📸 ஒரிஜினல் நோட் 70% வர காரணம் & தீர்வு\n\n"
                "மொபைல் கேமராவில் போட்டோ எடுக்கும்போது ஸ்கோர் குறைய 3 முக்கிய காரணங்கள்:\n\n"
                "1. **Background Margins (மேஜை பின்னணி):** மேஜை மீது வைத்து எடுக்கும்போது பின்னணியை நீக்க Auto-Contour Rectification உதவுகிறது.\n"
                "2. **முன்பக்கமா அல்லது பின்பக்கமா? (Front vs Reverse Side):** காந்தி படம் மற்றும் பச்சை Security Thread முன்பக்கத்தில் தான் இருக்கும்.\n"
                "3. **ஃப்ளாஷ் வெளிச்சம்:** கேமரா ஃப்ளாஷ் அடிக்கும்போது Security Thread நிற மாற்றம் மறைந்துவிடும். ரூம் வெளிச்சத்தில் எடுக்கவும்."
            )
        else:
            return (
                "### 📸 Why A Genuine Note Might Score 70% & How To Fix It\n\n"
                "False-suspicious scores during smartphone capture typically stem from 3 optical capture issues:\n\n"
                "1. **Table Background**: Strong contrast with colorful table backgrounds can impact aspect ratio detection. Use a plain dark background.\n"
                "2. **Reverse (Back) Side Uploaded**: Security thread and Mahatma Gandhi watermark are checked on the **front** side.\n"
                "3. **Camera Flash Reflection**: Harsh flash overexposes the metallic thread. Capture under natural diffuse room lighting."
            )

    def _handle_fake_note_guidelines(self, is_tamil: bool) -> str:
        if is_tamil:
            return (
                "### 🚨 கள்ள நோட்டு வந்தால் என்ன செய்ய வேண்டும்? (RBI 2025 விதிமுறைகள்)\n\n"
                "1. **மீண்டும் புழக்கத்தில் விடாதீர்கள் (Do NOT circulate):** கள்ள நோட்டை தெரிந்தே மற்றவர்களிடம் மாற்றுவது குற்றம் (BNS 2023 Section 179).\n"
                "2. **வங்கிக்கு கொண்டு செல்லுங்கள் (Handover to Bank):** எந்த ஒரு வங்கி கிளையிலும் ஒப்படைக்கலாம். வங்கி அதிகாரி **'COUNTERFEIT BANKNOTE IMPOUNDED'** என்று முத்திரை குத்துவார்.\n"
                "3. **ரசீது பெறுங்கள் (Acknowledgment Receipt):** வங்கி அதிகாரி உங்களுக்கு **Form Annex-I** முத்திரையிட்ட ரசீது தருவார்.\n"
                "4. **போலீஸ் புகார் (Police Reporting):** 4 நோட்டுகள் வரை மாதாந்திர அறிக்கை; 5 அல்லது அதற்கு மேல் இருந்தால் போலீசில் உடனடி FIR பதிவு செய்யப்படும்."
            )
        else:
            return (
                "### 🚨 RBI Guidelines: What To Do If You Receive A Fake Note\n\n"
                "1. **Do NOT Re-Circulate**: Knowingly spending or passing a counterfeit note is a cognizable criminal offense under BNS 2023 Section 179.\n"
                "2. **Tender at Any Bank Branch**: Take the suspect note to any commercial bank branch or RBI office.\n"
                "3. **Impounding Procedure**: The bank teller will stamp **'COUNTERFEIT BANKNOTE IMPOUNDED'** on it.\n"
                "4. **Demand an Acknowledgment**: Bank must issue you a stamped acknowledgment receipt (Form Annex-I).\n"
                "5. **Police Reporting Rule**: For up to 4 fake notes, banks submit monthly reports. For 5 or more fake notes in a single deposit, banks file an FIR with local police immediately."
            )

    def _get_denom_info(self, denom: str, is_tamil: bool = False) -> str:
        spec = INR_DENOMINATIONS.get(denom)
        if not spec:
            return f"No official specification found for ₹{denom}."

        if is_tamil:
            lines = [
                f"### 🇮🇳 RBI அதிகாரப்பூர்வ விவரம்: {spec['name']} ({spec['symbol']})",
                f"* **அடிப்படை நிறம்:** {spec['base_color']}",
                f"* **அளவுகள்:** {spec['dimensions_mm']['width']} mm × {spec['dimensions_mm']['height']} mm (விகிதம்: ~{spec['aspect_ratio']:.2f})",
                f"* **பார்வையற்றோருக்கான குறி:** {spec['identification_mark']}",
                f"* **பிளீட் கோடுகள்:** {spec['bleed_lines']['pattern']} ({spec['bleed_lines']['layout']})",
                f"* **பாதுகாப்பு கம்பி:** {spec['security_thread']['type']} ({spec['security_thread']['normal_color']} to {spec['security_thread']['tilted_color']})",
                "",
                "#### 5-நொடி சரிபார்ப்பு:",
                "1. **காலர் உரசும் சோதனை:** காந்திஜி காலர் மற்றும் அசோக தூணில் சொரசொரப்பான raised ink உணருங்கள்.",
                "2. **நிற மாற்றம்:** 45° சாய்த்தால் பச்சை நிறம் நீலமாக மாறும்.",
                "3. **வெளிச்சத்தில்:** காந்திஜி முகம் மற்றும் ₹500 ஒளிவட்டம் தெரியும்."
            ]
        else:
            lines = [
                f"### 🇮🇳 RBI Specification: {spec['name']} ({spec['symbol']})",
                f"* **Base Color Palette:** {spec['base_color']}",
                f"* **Dimensions:** {spec['dimensions_mm']['width']} mm × {spec['dimensions_mm']['height']} mm (Aspect Ratio: ~{spec['aspect_ratio']:.2f})",
                f"* **Tactile Identification Mark (for Visually Impaired):** {spec['identification_mark']}",
                f"* **Angular Bleed Lines:** {spec['bleed_lines']['pattern']} ({spec['bleed_lines']['layout']})",
                f"* **Security Thread:** {spec['security_thread']['type']} (Shifts from {spec['security_thread']['normal_color']} to {spec['security_thread']['tilted_color']} when tilted)",
                "",
                "#### Quick Real-Time Counter Checklist:",
                "1. **5-Sec Intaglio Scratch:** Feel raised ink on Mahatma Gandhi's collar and the Ashoka Pillar.",
                "2. **Color Shift:** Tilt note 45° to see thread change from Pure Green to Cerulean Blue.",
                "3. **Phone Torch:** Backlight exposes 3D Gandhi portrait + denomination numeral watermark."
            ]
        return "\n".join(lines)
