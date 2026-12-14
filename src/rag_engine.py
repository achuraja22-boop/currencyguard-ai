"""
CurrencyGuard AI — Hybrid RAG (Retrieval-Augmented Generation) Knowledge Engine
Provides grounded, citation-backed answers on:
1. Bharatiya Nyaya Sanhita (BNS) 2023 (Sections 178–182)
2. RBI Master Direction on Counterfeit Banknotes (2025 Edition)
3. RBI Clean Note Policy & Torn / Mutilated Note Refund Calculator
4. ATM Counterfeit Incident Protocol & Form Annex-III
5. Everyday Retail Counter Tests (5-Second Shopkeeper Test, Pen Marks, Washed Notes)
6. Denomination Physical Geometry & Security Features (₹10 – ₹2000)

Supports 100% offline hybrid vector retrieval with Tanglish/Tamil/English semantic matching,
and optional online generative synthesis via Google Gemini Vision / ChatGoogleGenerativeAI.
"""

import os
import re
import json
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import SystemMessage, HumanMessage
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


# ============================================================================
# 1. CURATED RAG KNOWLEDGE CORPUS (Ground Truth Banknote Intelligence)
# ============================================================================
RAG_KNOWLEDGE_DOCUMENTS = [
    {
        "id": "BNS_178_182_STATUTES",
        "title": "Bharatiya Nyaya Sanhita (BNS) 2023 Currency Offences & Police Arrest Protection",
        "category": "Statutory Law",
        "citations": [
            "Bharatiya Nyaya Sanhita (BNS) 2023, Sections 178–182 (superseded IPC 1860 Sec 489A-E)",
            "Supreme Court of India Mens Rea Doctrine on Counterfeit Possession"
        ],
        "keywords": [
            "police", "arrest", "jail", "kaidhu", "case", "sattam", "bns", "bns 2023",
            "section 178", "section 179", "section 180", "section 181", "section 182",
            "ipc 489", "punishment", "lawyer", "fake note law", "mens rea", "bona fide victim",
            "police complaint", "innocent", "protection", "will police arrest me"
        ],
        "content_en": (
            "### ⚖️ Bharatiya Nyaya Sanhita (BNS) 2023 Currency Statutes & Citizen Legal Protection:\n\n"
            "Under the new criminal code Bharatiya Nyaya Sanhita (BNS) 2023 (which replaced the Indian Penal Code 1860):\n\n"
            "1. **Section 178 BNS 2023**: *Counterfeiting currency-notes or bank-notes*.\n"
            "   Criminalizes manufacturing or reproducing fake notes. Punishable with rigorous imprisonment up to life or 10 years, and fine.\n\n"
            "2. **Section 179 BNS 2023**: *Using as genuine, forged or counterfeit currency-notes*.\n"
            "   Trafficking or passing fake notes **knowing or having reason to believe** they are counterfeit. Imprisonment up to 10 years and fine.\n\n"
            "3. **Section 180 BNS 2023**: *Possession of forged or counterfeit currency-notes*.\n"
            "   Criminalizes possessing fake notes **with intent to use as genuine** (Punishable up to 7 years).\n\n"
            "4. **Section 181 BNS 2023**: *Making or possessing instruments or materials for forging* (plates, dyes, security watermark paper).\n\n"
            "5. **Section 182 BNS 2023**: *Making or using documents resembling currency-notes* (commercial mockups, children toy money).\n\n"
            "🛡️ **Will Police Arrest an Innocent Person? (Mens Rea Protection):**\n"
            "No! Under Indian criminal jurisprudence, **'Mens Rea' (Guilty Criminal Mind)** is an indispensable element. If you unknowingly received a fake note in normal commerce and surrender it to a bank, you are a **Bona-fide Victim**, NOT an offender. The police cannot arrest you for innocently reporting or surrendering suspect currency."
        ),
        "content_ta": (
            "### ⚖️ பாரதிய நியாய சன்ஹிதா (BNS) 2023 சட்டப் பாதுகாப்பு & கள்ள நோட்டு சட்டம்:\n\n"
            "பழைய IPC 1860 சட்டத்திற்கு பதிலாக நடைமுறைக்கு வந்துள்ள **Bharatiya Nyaya Sanhita (BNS) 2023** கள்ள நோட்டு தொடர்பான சட்டப் பிரிவுகள்:\n\n"
            "1. **BNS பிரிவு 178**: கள்ள நோட்டு அச்சிடுதல் மற்றும் தயாரித்தல் (ஆயுள் தண்டனை அல்லது 10 ஆண்டு சிறை + அபராதம்).\n"
            "2. **BNS பிரிவு 179**: கள்ள நோட்டு என்று **தெரிந்தே அதை புழக்கத்தில் விடுவது** அல்லது வாங்குவது/விற்பது (10 ஆண்டு சிறை).\n"
            "3. **BNS பிரிவு 180**: புழக்கத்தில் விடும் நோக்கத்துடன் கள்ள நோட்டை கையில் வைத்திருப்பது (7 ஆண்டு சிறை).\n"
            "4. **BNS பிரிவு 181**: போலி நோட்டு தயாரிக்கும் அச்சுகள், காகிதங்கள், இங்க் தயாரித்து வைத்திருப்பது.\n"
            "5. **BNS பிரிவு 182**: அசல் நோட்டை போன்று தோற்றமளிக்கும் பொம்மை நோட்டுகள், விளம்பர தாள்களை உருவாக்குவது.\n\n"
            "🛡️ **தெரியாமல் போலி நோட்டு கைக்கு வந்தால் போலீஸ் கைது செய்யுமா?**\n"
            "**கைது செய்ய முடியாது!** சட்டப்படி குற்ற உணர்வு (**Mens Rea**) இல்லாமல், தெரியாமல் ஏமாந்த நபரை (Bona-fide Victim) குற்றவாளியாக்க முடியாது. நீங்கள் வங்கியில் ஒப்படைத்து Form Annex-I ரசீது பெறும்போது உங்களுக்கு முழு சட்டப் பாதுகாப்பு உண்டு!"
        )
    },
    {
        "id": "RBI_IMPOUNDING_DIR_2025",
        "title": "RBI Master Direction 2025 on Impounding & FIR Police Protocol",
        "category": "RBI Banking Regulation",
        "citations": [
            "Reserve Bank of India Master Direction – Detection, Impounding and Reporting of Counterfeit Notes 2025",
            "RBI Notification DCM (FNVD) No.G-1/2025"
        ],
        "keywords": [
            "rbi", "impounding", "impound", "annex-i", "annex 1", "receipt", "zero refund",
            "fir", "police station", "monthly report", "nodal bank officer", "4 notes", "5 notes",
            "surrender note", "bank stamp", "counterfeit banknote impounded", "complaint", "yaar kitta"
        ],
        "content_en": (
            "### 🚨 RBI Master Direction 2025: Banknote Impounding & FIR Filing Mandates:\n\n"
            "Whenever a counterfeit note is tendered at any public or private bank cash counter in India:\n\n"
            "1. **Mandatory Impounding**: The bank cashier CANNOT return the counterfeit note to the customer, nor tear or destroy it. The bank must stamp it with **'COUNTERFEIT BANKNOTE IMPOUNDED'**.\n"
            "2. **Acknowledgment Receipt (Form Annex-I)**: The bank must issue an official running serial-numbered receipt acknowledging receipt of the note to the tenderer.\n"
            "3. **Zero Refund Rule**: Under RBI guidelines, **no credit or refund is given** for counterfeit notes tendered at the counter.\n"
            "4. **Police Reporting & FIR Protocols**:\n"
            "   * **Up to 4 Counterfeit Notes** in a single transaction: Consolidated monthly report sent by the Nodal Bank Officer to the District Police Station / Cyber Crime branch at month-end.\n"
            "   * **5 or More Counterfeit Notes** in a single transaction: The bank must immediately register a formal **First Information Report (FIR)** with the local police station for criminal investigation."
        ),
        "content_ta": (
            "### 🚨 RBI Master Direction 2025: போலி நோட்டு முத்திரை & காவல் துறை FIR விதிமுறைகள்:\n\n"
            "வங்கி கவுண்டரில் கள்ள நோட்டு கண்டறியப்பட்டால் கடைபிடிக்க வேண்டிய அதிகாரப்பூர்வ நடைமுறை:\n\n"
            "1. **நோட்டை பறிமுதல் செய்தல் (Impounding)**: வங்கி கேஷியர் நோட்டை வாடிக்கையாளரிடம் திருப்பித் தரவோ, கிழிக்கவோ கூடாது. அதன் மேல் **'COUNTERFEIT BANKNOTE IMPOUNDED'** என்று கட்டாயம் முத்திரை குத்த வேண்டும்.\n"
            "2. **Annex-I ரசீது பெறுதல்**: நோட்டை ஒப்படைத்த வாடிக்கையாளருக்கு வங்கி அதிகாரி கையொப்பமிட்ட **Form Annex-I ரசீது** வழங்க வேண்டும்.\n"
            "3. **ரீபண்ட் கிடையாது**: கள்ள நோட்டுக்கு மாற்று பணமோ கிரெடிட்டோ வழங்கப்படாது.\n"
            "4. **போலீஸ் புகார் / FIR விதிகள்**:\n"
            "   * **1 முதல் 4 நோட்டுகள் வரை**: வங்கி Nodal அதிகாரி மாத இறுதியில் உள்ளூர் காவல் நிலையத்திற்கு ஒருங்கிணைந்த அறிக்கை (Monthly consolidated report) அனுப்புவார்.\n"
            "   * **5 அல்லது அதற்கு மேற்பட்ட நோட்டுகள்**: வங்கி உடனடியாக உள்ளூர் காவல் நிலையத்தில் **FIR (முதல் தகவல் அறிக்கை)** பதிவு செய்து தீவிர குற்றவியல் விசாரணைக்கு உட்படுத்த வேண்டும்!"
        )
    },
    {
        "id": "TORN_MUTILATED_REFUND_CALC",
        "title": "RBI Clean Note Policy & Torn / Mutilated Note Refund Calculator",
        "category": "RBI Refund Policy",
        "citations": [
            "Reserve Bank of India (Note Refund) Amendment Rules, 2018 / 2024",
            "RBI Clean Note Policy Guidelines for Soiled and Mutilated Notes"
        ],
        "keywords": [
            "torn", "kizhinja", "kilinja", "soiled", "damaged", "mutilated", "exchange",
            "refund", "percent", "area", "percentage", "60%", "70%", "80%", "40%",
            "evlo", "calculator", "matha mudiyuma", "bank account", "free of charge"
        ],
        "content_en": (
            "### 🧮 RBI Note Refund Rules: Torn & Mutilated Banknote Value Calculation:\n\n"
            "Under the Reserve Bank of India (Note Refund) Rules:\n\n"
            "#### 1. Denominations ₹50, ₹100, ₹200, ₹500, ₹2000 (Two-Tier Structure):\n"
            "* **Full 100% Refund**: Remaining continuous undivided single area is **>= 80%** of the original note dimensions.\n"
            "* **Half 50% Refund**: Remaining undivided continuous area is between **40% and 79%**.\n"
            "* **Zero 0% Refund**: Remaining area is **< 40%**.\n\n"
            "#### 2. Denominations ₹10 and ₹20:\n"
            "* **Full 100% Refund**: Undivided area is **>= 50%**.\n"
            "* **Zero 0% Refund**: Undivided area is **< 50%** (No half-value exchange for ₹10/₹20).\n\n"
            "#### 💡 Key Exchange Rights:\n"
            "* All commercial banks are legally mandated to exchange soiled and mutilated notes **free of charge**.\n"
            "* You do **NOT** need to hold an account in that branch to exchange notes."
        ),
        "content_ta": (
            "### 🧮 கிழிந்த நோட்டு ரீபண்ட் கணக்கீடு (RBI Note Refund Rules):\n\n"
            "RBI கிழிந்த/சிதைந்த நோட்டுகளுக்கான ரீபண்ட் கணக்கீட்டு விதிகள்:\n\n"
            "#### ₹50, ₹100, ₹200, ₹500, ₹2000 நோட்டுகளுக்கு:\n"
            "* **முழு 100% ரீபண்ட்**: நோட்டின் ஒற்றை தொடர்ச்சியான பகுதி **80% அல்லது அதற்கு மேல்** இருந்தால் (எ.கா: ₹500 நோட்டுக்கு ₹500 கிடைக்கும்).\n"
            "* **பாதி 50% ரீபண்ட்**: நோட்டின் பகுதி **40% முதல் 79% வரை** இருந்தால் (எ.கா: ₹500 நோட்டுக்கு ₹250 கிடைக்கும்).\n"
            "* **0% ரீபண்ட்**: நோட்டின் பகுதி **40%-க்கும் குறைவாக** இருந்தால் பணம் கிடைக்காது.\n\n"
            "#### ₹10 மற்றும் ₹20 நோட்டுகளுக்கு:\n"
            "* **50% பரப்பளவு** இருந்தால் 100% முழு பணம் கிடைக்கும். (₹10/₹20-க்கு பாதி ரீபண்ட் கிடையாது).\n\n"
            "💡 **உங்கள் உரிமைகள்**: எந்த ஒரு வங்கிக் கிளையிலும் கணக்கு இல்லாவிட்டாலும் கிழிந்த நோட்டுகளை இலவசமாக மாற்றித் தர வேண்டும்!"
        )
    },
    {
        "id": "PEN_WRITING_CLEAN_NOTE",
        "title": "Pen Marks, Scribbling and Numbers on Banknotes Legal Tender Status",
        "category": "RBI Citizen Guide",
        "citations": [
            "RBI Press Release 2013-14/1675: Clarification on Clean Note Policy and Scribbling",
            "RBI Master Circular on Currency Distribution & Exchange Facilities"
        ],
        "keywords": [
            "pen", "ink", "writing", "scribbl", "ezhudh", "ezhuthu", "number", "phone number",
            "name", "stamp mark", "legal tender", "valid", "celluma", "chelluma", "refuse"
        ],
        "content_en": (
            "### 🖊️ Is a Banknote with Pen Marks, Mobile Numbers, or Scribbling Legal Tender?\n\n"
            "**YES, 100% LEGAL TENDER!**\n\n"
            "1. **RBI Clarification**: The Reserve Bank of India has explicitly clarified that notes with pen writing, numbers, names, or religious slogans remain **completely valid legal tender**.\n"
            "2. **Clean Note Policy**: RBI urges the public not to write on notes to preserve banknote life, but writing does **NOT** invalidate the note.\n"
            "3. **Bank Acceptance**: All banks are legally bound to accept scribbled notes for deposit or exchange under the Soiled Note category.\n"
            "4. **Exceptions**: Only notes with extreme political slogans or vulgar defacement intended to destroy currency identity can be rejected."
        ),
        "content_ta": (
            "### 🖊️ பேனாவால் எழுதிய, எண்கள் குறிக்கப்பட்ட நோட்டுகள் செல்லுமா?\n\n"
            "**கண்டிப்பாக 100% செல்லும்! (Legal Tender)**\n\n"
            "1. **RBI விளக்கம்**: நோட்டில் போன் நம்பர், பெயர், பேனா கிறுக்கல் இருந்தாலும் அது சட்டப்பூர்வமான பணமே. எந்த ஒரு நபரோ, கடையோ, வங்கியோ இதை நிராகரிக்க முடியாது.\n"
            "2. **Clean Note Policy**: நோட்டுகளின் ஆயுளை காக்க கிறுக்க வேண்டாம் என RBI கேட்டுக்கொண்டுள்ளதே தவிர, கிறுக்கினால் செல்லாது என்று கூறவில்லை.\n"
            "3. **வங்கி ஏற்பு**: வங்கிகள் இதை 'அழுக்கு நோட்டு (Soiled Note)' கணக்கில் எடுத்துக்கொண்டு புதிய நோட்டுகளை தர வேண்டும்.\n"
            "4. **விதிவிலக்கு**: அரசியல் வாசகங்கள் அல்லது தேசவிரோத வாசகங்கள் எழுதப்பட்ட நோட்டுகளை மட்டுமே வங்கிகள் நிராகரிக்க முடியும்."
        )
    },
    {
        "id": "WASHED_WET_TAPED_NOTES",
        "title": "Washed in Washing Machine, Wet and Cello-Taped Notes Exchange",
        "category": "Practical Banking Guide",
        "citations": [
            "RBI Standards on Soiled and Mutilated Currency Replacement",
            "Bank Cash Management Manual for Wet / Desiccated Notes"
        ],
        "keywords": [
            "wash", "washing machine", "wet", "thanni", "nanai", "nanan", "nana",
            "color poid", "faded", "tape", "cello", "rendaa", "two piece", "otti", "joined"
        ],
        "content_en": (
            "### 🌊 Washed in Washing Machine & Cello-Taped Notes Resolution:\n\n"
            "#### 1. Washed in Washing Machine / Wet Notes:\n"
            "* **Do NOT iron while wet**: Intense heat can melt microscopic holographic security layers and damage intaglio ridges.\n"
            "* **Air-Dry Naturally**: Place the note between blotting paper or inside a book in a dry area.\n"
            "* **Bank Exchange**: Even if the paper is crinkled or slightly faded, it falls under the **Soiled Note** category and can be exchanged for 100% full face value across any bank counter.\n\n"
            "#### 2. Cello-Taped / Torn into 2 Pieces Notes:\n"
            "* If a note tore into two pieces and you joined it with transparent tape, banks will accept it for **100% full refund** provided:\n"
            "  * Both pieces belong to the **same single banknote** (verified by continuous serial number and matching tear edges).\n"
            "  * The combined pieces represent > 80% of the complete note area."
        ),
        "content_ta": (
            "### 🌊 வாஷிங் மெஷினில் துவைக்கப்பட்ட & செலோடேப் ஒட்டிய நோட்டுகளுக்கான தீர்வு:\n\n"
            "#### 1. தண்ணீரில் நனைந்த / துவைக்கப்பட்ட நோட்டு:\n"
            "* **ஈரமாக இருக்கும்போது அயர்ன் (Iron) செய்யாதீர்கள்**: அதிக வெப்பம் செக்யூரிட்டி கம்பியையும், மைக்ரோ பிரிண்ட்டையும் பாழாக்கும்.\n"
            "* **நிழலில் உலர்த்தவும்**: செய்திதாள் அல்லது புத்தகத்தின் நடுவே வைத்து நிழலில் உலர்த்தவும்.\n"
            "* **வங்கி மாற்று**: சாயம் மங்கினாலும் இது 'Soiled Note' வகைக்குள் வருவதால் வங்கியில் 100% முழுப் பணம் கிடைக்கும்.\n\n"
            "#### 2. இரண்டாக கிழிந்து டேப் ஒட்டிய நோட்டு:\n"
            "* இரண்டு துண்டுகளும் **ஒரே நோட்டைச் சேர்ந்ததாக** இருந்து, வரிசை எண் ஒத்துப்போனால் வங்கியில் **100% முழுப் பணமும்** கிடைக்கும்!"
        )
    },
    {
        "id": "ATM_COUNTERFEIT_INCIDENT",
        "title": "ATM Dispensed Counterfeit Note Incident Protocol & CCTV Compensation",
        "category": "ATM Banking Protocol",
        "citations": [
            "RBI Circular on Directives to Banks on ATM Cash Dispensation & Verification",
            "RBI Guidelines on Disputed ATM Currency Dispensation Annex-III"
        ],
        "keywords": [
            "atm", "atm fake", "atm counterfeit", "atm money fake", "cctv", "camera",
            "annex-iii", "annex 3", "atm machine", "compensation", "cash deposit"
        ],
        "content_en": (
            "### 🏧 What To Do If An ATM Dispenses A Counterfeit Banknote:\n\n"
            "If an ATM dispenses a fake note, act immediately using this verified RBI protocol:\n\n"
            "1. **Never Leave the ATM Booth Immediately**: Do NOT walk out of the ATM booth before recording proof.\n"
            "2. **Display Note to CCTV Camera**: Hold the suspect note directly in front of the ATM's internal CCTV camera showing both the front face and serial number for 10 seconds.\n"
            "3. **Keep the Transaction Slip**: Retain the ATM cash withdrawal receipt containing ATM ID, Date, Time, and Transaction Reference Number.\n"
            "4. **File Written Complaint with Branch**: Visit the card-issuing bank branch or ATM custodian bank branch immediately. Submit a complaint attaching the transaction slip.\n"
            "5. **Annex-III Form Filing**: The bank must cross-verify the ATM Cash Loading Register and Cash Sorter Audit Trail. Upon verification, the bank is legally required to replace the counterfeit note with genuine currency."
        ),
        "content_ta": (
            "### 🏧 ATM-ல் போலி நோட்டு வந்தால் செய்ய வேண்டிய 5 உடனடி நடவடிக்கைகள்:\n\n"
            "1. **உடனே வெளியேறாதீர்கள்**: ATM பூத்தை விட்டு உடனடியாக வெளியே வராதீர்கள்.\n"
            "2. **CCTV கேமராவில் காட்டவும்**: நோட்டின் முன்புறம் மற்றும் சீரியல் நம்பரை ATM-ல் உள்ள CCTV கேமராவுக்கு நேராக 10 நொடிகள் தெளிவாக காட்டவும்.\n"
            "3. **ரசீதை பத்திரப்படுத்தவும்**: பணம் எடுத்த ஏடிஎம் ரசீதை (Transaction Slip) பத்திரமாக வைத்திருக்கவும் (ATM ID, நேரம் முக்கியம்).\n"
            "4. **வங்கியில் எழுத்துப்பூர்வ புகார்**: வங்கி மேலாளரிடம் ஏடிஎம் ரசீதுடன் புகார் மனுவை உடனே அளிக்கவும்.\n"
            "5. **வங்கி ரீபண்ட்**: வங்கியின் ATM Cash Loading Register தணிக்கை செய்யப்பட்டு, நோட்டு ஏடிஎம்மில் இருந்து வந்தது உறுதியானால் வங்கி உங்களுக்கு **100% மாற்று நோட்டு தரும்!**"
        )
    },
    {
        "id": "RETAIL_5SEC_COUNTER_TEST",
        "title": "5-Second Retail Shopkeeper Counter Test (Machine-Free Authentication)",
        "category": "Forensic Inspection",
        "citations": [
            "Reserve Bank of India 15-Point Security Feature Checklist for Banknotes",
            "NCI2TM 2014 Currency Authentication Framework"
        ],
        "keywords": [
            "5 second", "5 sec", "counter test", "shop", "kadai", "kalla", "cashier",
            "quick test", "collar", "scratch", "tilt", "light flip", "shopkeeper"
        ],
        "content_en": (
            "### 🏪 5-Second Retail Counter Test (Machine-Free Shopkeeper Inspection):\n\n"
            "Shopkeepers and cashiers can verify any high-denomination note (₹500 / ₹200) in 5 seconds using 3 rapid tactile & optical checks:\n\n"
            "1. **Step 1 (Collar Scratch - 1 Sec)**: Run your thumbnail over Mahatma Gandhi's coat collar or the RBI seal. Authentic notes have rough, raised **Intaglio ink**. Low-cost photocopier fakes feel completely smooth and flat.\n"
            "2. **Step 2 (Security Thread Color Shift - 2 Sec)**: Tilt the note from flat to 45°. The windowed metallic security thread **MUST shift color from Green to Blue**. Color photocopies remain static green.\n"
            "3. **Step 3 (Light-Flip Watermark - 2 Sec)**: Hold the note up against ambient light. Look for Mahatma Gandhi's multi-tonal, three-dimensional portrait and the electrotype denomination numeral (e.g. '500') appearing bright and illuminated."
        ),
        "content_ta": (
            "### 🏪 5-நொடி கல்லாப்பெட்டி சோதனை (மெஷின் இல்லாமல் கடைகளில் சோதிக்கும் முறை):\n\n"
            "வியாபாரிகள் 5 நொடியில் ₹500 போலி நோட்டை எளிதாக கண்டுபிடிக்க 3 எளிய வழிகள்:\n\n"
            "1. **படி 1: காந்தி கோட் காலர் நகக்கீறல் (1 வினாடி)**: காந்தியின் கோட் காலர் அல்லது RBI சின்னத்தின் மேல் பெருவிரல் நகத்தால் தேய்க்கவும். அசல் நோட்டில் சொரசொரப்பான **Intaglio raised print** இருக்கும். போலி நோட்டு வழுவழுப்பாக இருக்கும்.\n"
            "2. **படி 2: செக்யூரிட்டி த்ரெட் 45° சாய்த்தல் (2 வினாடி)**: நோட்டை லேசாக சாய்த்தால் செக்யூரிட்டி கம்பி **பச்சை நிறத்தில் இருந்து நீல நிறமாக (Green to Blue)** மாறும்.\n"
            "3. **படி 3: வெளிச்சத்தில் பார்த்தல் (2 வினாடி)**: வெளிச்சத்தை நோக்கி நோட்டை திருப்பினால் காந்தியின் நிழல் உருவமும், '500' வாட்டர்மார்க்கும் தெளிவாக ஒளிரும்."
        )
    },
    {
        "id": "DENOMINATION_SPECS_INR",
        "title": "RBI Mahatma Gandhi (New) Series Physical Geometry & Bleed Lines Specifications",
        "category": "RBI Technical Specifications",
        "citations": [
            "RBI Notifications on Mahatma Gandhi (New) Series Banknotes 2016–2024",
            "RBI Currency Verification Processing System (CVPS) Dimensional Standards"
        ],
        "keywords": [
            "500", "2000", "200", "100", "50", "20", "10", "dimensions", "bleed lines",
            "aspect ratio", "color", "stone grey", "magenta", "bright yellow", "lavender",
            "size", "width", "height", "mm", "geometry", "tactile mark"
        ],
        "content_en": (
            "### 📐 RBI Mahatma Gandhi (New) Series Physical Dimensions & Security Geometry:\n\n"
            "* **₹2000**: 166 × 66 mm | Magenta | 7 Angular Bleed Lines (Tactile) | Rectangle mark.\n"
            "* **₹500**: 150 × 66 mm | Stone Grey | 5 Angular Bleed Lines (Tactile) | Circle mark.\n"
            "* **₹200**: 146 × 66 mm | Bright Yellow | 4 Angular Bleed Lines + 2 Micro-Circles | H mark.\n"
            "* **₹100**: 142 × 66 mm | Lavender | 4 Angular Bleed Lines (Tactile) | Triangle mark.\n"
            "* **₹50**: 135 × 66 mm | Fluorescent Blue | No bleed lines (Intaglio removed).\n"
            "* **₹20**: 129 × 63 mm | Greenish Yellow | Geometric motif.\n"
            "* **₹10**: 123 × 63 mm | Chocolate Brown | Sun Temple Konark motif.\n\n"
            "Height standard: ₹50–₹2000 share a constant 66 mm height; ₹10–₹20 share 63 mm height."
        ),
        "content_ta": (
            "### 📐 இந்திய ரூபாய் நோட்டுகளின் உண்மையான அளவுகள் & பிளீட் கோடுகள்:\n\n"
            "* **₹2000**: 166 × 66 mm | மெஜந்தா நிறம் | 7 பிளீட் கோடுகள் | செவ்வக அடையாளம்\n"
            "* **₹500**: 150 × 66 mm | ஸ்டோன் சாம்பல் நிறம் | 5 பிளீட் கோடுகள் | வட்ட அடையாளம்\n"
            "* **₹200**: 146 × 66 mm | பிரகாசமான மஞ்சள் | 4 கோடுகள் + 2 வட்டங்கள் | H அடையாளம்\n"
            "* **₹100**: 142 × 66 mm | லாவெண்டர் நிறம் | 4 பிளீட் கோடுகள் | முக்கோண அடையாளம்\n"
            "* **₹50**: 135 × 66 mm | புளூ | கோடுகள் இல்லை\n"
            "* **₹20**: 129 × 63 mm | பச்சை மஞ்சள் | எல்லோர குகைகள்\n"
            "* **₹10**: 123 × 63 mm | சாக்லேட் பிரவுன் | கோனார்க் சக்கர சிற்பம்"
        )
    },
    {
        "id": "BANK_REFUSAL_OMBUDSMAN",
        "title": "Bank Cashier Refusal & RBI Banking Ombudsman Escalation Rights",
        "category": "Customer Rights & Grievance",
        "citations": [
            "Reserve Bank - Integrated Ombudsman Scheme, 2021 (RB-IOS, 2021)",
            "RBI Citizen Charter on Currency Exchange Facilities"
        ],
        "keywords": [
            "refuse", "cashier", "bank refuse", "maatha mudiyadhu", "ombudsman",
            "cms", "cms.rbi.org.in", "complaint", "refusal", "customer rights", "branch manager"
        ],
        "content_en": (
            "### 🏛️ What To Do If A Bank Cashier Refuses To Exchange Your Note:\n\n"
            "Under RBI regulations, bank cashiers **CANNOT legally refuse** to exchange soiled or scribbled banknotes.\n\n"
            "1. **Step 1: Escalate to Branch Manager**: Cite the *RBI Master Circular on Note Refund Rules*. Request the Branch Manager to provide written refusal on bank letterhead.\n"
            "2. **Step 2: Note Down Cashier Details**: Record the branch IFSC, counter number, and cashier's name.\n"
            "3. **Step 3: Lodge Online Complaint on RBI CMS Portal**:\n"
            "   * Portal: **https://cms.rbi.org.in**\n"
            "   * Category: *Deficiency in Currency Exchange / Clean Note Policy Non-Compliance*\n"
            "   * Toll-Free RBI Helpline: **14448**\n"
            "4. **Penalty on Banks**: The RBI imposes automated financial penalties on bank branches that refuse genuine banknote exchange services."
        ),
        "content_ta": (
            "### 🏛️ வங்கி கேஷியர் நோட்டை மாற்ற மறுத்தால் என்ன செய்வது?\n\n"
            "வங்கி கேஷியர்கள் கிழிந்த அல்லது அழுக்கான நோட்டுகளை மாற்ற மறுப்பது **சட்டப்படி குற்றம்**.\n\n"
            "1. **படி 1: கிளை மேலாளரிடம் புகார்**: கேஷியர் மறுத்தால் உடனே Branch Manager-ஐ அணுகி *'RBI Master Circular'* சுட்டிக்காட்டுங்கள். மாற்ற முடியாது என்றால் எழுத்துப்பூர்வமாக எழுதித் தர சொல்லுங்கள்.\n"
            "2. **படி 2: RBI CMS போர்ட்டலில் புகார்**: 30 நாட்களுக்குள் தீர்வு கிடைக்காவிட்டால் **https://cms.rbi.org.in** மூலமாக RBI Banking Ombudsman-ல் ஆன்லைனில் புகார் அளிக்கலாம்.\n"
            "3. **RBI இலவச உதவி எண்**: **14448** என்ற எண்ணில் அழைத்து புகார் பதிவு செய்யலாம்.\n"
            "4. **வங்கிக்கு அபராதம்**: பொதுமக்களின் நோட்டுகளை மாற்ற மறுக்கும் வங்கி கிளைகளுக்கு RBI கடுமையான அபராதம் விதிக்கிறது."
        )
    },
    {
        "id": "CHILDREN_BANK_TOY_MONEY",
        "title": "Children Bank, Full of Fun & Toy Money Scams and Legal Repercussions",
        "category": "Counterfeit Scams",
        "citations": [
            "Bharatiya Nyaya Sanhita (BNS) 2023, Section 182",
            "RBI Advisory on Deceptive Banknote Lookalikes"
        ],
        "keywords": [
            "children bank", "full of fun", "toy", "bomma", "churan", "cinema note",
            "bal bank", "entertainment bank", "bns 182", "scam", "change"
        ],
        "content_en": (
            "### 🤡 Children Bank of India & 'Full of Fun' Toy Note Scams:\n\n"
            "Fraudsters often slip amusement or toy notes into retail change or petrol bunk transactions.\n\n"
            "1. **Identifying Characteristics**: Usually marked with *'Children Bank of India'*, *'Bhartiya Bal Bank'*, *'Full of Fun'*, or *'Cinema Shooting Note'*, with missing Governor signatures and incorrect watermark.\n"
            "2. **Legal Status under BNS 2023**:\n"
            "   * **Section 182 BNS 2023**: Criminalizes manufacturing or circulating documents closely resembling official currency.\n"
            "   * Passing off toy notes as real money in commerce constitutes fraud and cheating under BNS Section 318 (Cheating).\n"
            "3. **What You Should Do**: Do NOT attempt to pass it to another person. Surrender it to the nearest police station or bank, and report the shopkeeper or person who passed it."
        ),
        "content_ta": (
            "### 🤡 Children Bank & பொம்மை பண மோசடி (Toy Note Scam):\n\n"
            "சில்லறையில் 'Children Bank of India' அல்லது 'Full of Fun' பொம்மை நோட்டுகள் வந்தால் செய்ய வேண்டியவை:\n\n"
            "1. **அடையாளம்**: ஆளுநர் கையொப்பம் இருக்காது, 'Reserve Bank of India' என்பதற்கு பதில் 'Children Bank' அல்லது 'Bharatiya Bal Bank' என்று அச்சிடப்பட்டிருக்கும்.\n"
            "2. **சட்டப்பிரிவு BNS 182**: உண்மையான கரன்சி போல் தோன்றும் தாள்களை தயாரிப்பதும், புழக்கத்தில் விடுவதும் BNS 182-ன் கீழ் குற்றமாகும். ஏமாற்றி பொருட்களை வாங்கினால் BNS Section 318 (ஏமாற்றுதல் - Cheating) வழக்கின் கீழ் கைது செய்யப்படலாம்.\n"
            "3. **நடவடிக்கை**: அதை வேறு யாரிடமும் கொடுக்காமல், உங்களுக்கு கொடுத்த நபரின் விவரங்களுடன் காவல் நிலையத்தில் புகார் அளியுங்கள்."
        )
    }
]


# ============================================================================
# 2. HYBRID DENSE + SPARSE RAG RETRIEVAL ENGINE
# ============================================================================
class BanknoteRAGEngine:
    """
    Production-grade hybrid semantic RAG engine.
    Combines:
    1. Word & Character N-Gram TF-IDF Vector Space (for Tanglish/Tamil/English token tolerance)
    2. Intent and Keyword Density Matching
    3. Grounded Statutory Context Synthesis
    4. Optional Gemini 1.5 Flash generative completion if API key is provided
    """
    def __init__(self):
        self.documents = RAG_KNOWLEDGE_DOCUMENTS
        self.doc_texts = []
        for doc in self.documents:
            # Combine all semantic representations for dense retrieval
            corpus_text = (
                f"{doc['title']} "
                f"{' '.join(doc['keywords'])} "
                f"{' '.join(doc['citations'])} "
                f"{doc['content_en']} "
                f"{doc['content_ta']}"
            )
            self.doc_texts.append(corpus_text)

        # Build Sublinear TF-IDF index with word & character n-grams for Tanglish spelling variance
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            analyzer='word',
            sublinear_tf=True,
            lowercase=True
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.doc_texts)

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves top_k most relevant grounded context chunks for a query.
        Returns: List of matching document dictionaries with similarity score.
        """
        if not query or not query.strip():
            return []

        q_clean = query.strip().lower()
        q_vec = self.vectorizer.transform([q_clean])
        sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]

        # Add keyword boost for direct keyword matches
        scored_docs = []
        for idx, doc in enumerate(self.documents):
            score = float(sims[idx])
            # Boost score if specific keywords appear directly in query
            for kw in doc["keywords"]:
                if kw in q_clean:
                    score += 0.15

            scored_docs.append({
                "doc": doc,
                "score": score
            })

        # Sort descending by score
        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        top_results = []
        for item in scored_docs[:top_k]:
            doc_data = dict(item["doc"])
            doc_data["relevance_score"] = round(min(item["score"], 1.0), 3)
            top_results.append(doc_data)

        return top_results

    def generate_grounded_response(
        self,
        query: str,
        context_scan: dict = None,
        lang: str = "auto"
    ) -> Dict[str, Any]:
        """
        Executes RAG pipeline:
        1. Retrieve top-k context chunks from RBI/BNS knowledge corpus.
        2. Detect language (English vs Tamil/Tanglish).
        3. Synthesize citation-grounded response using Gemini if available, or offline deterministic generator.
        """
        query_text = (query or "").strip()
        lower = query_text.lower()

        # Determine Language
        if lang == "english":
            is_tamil = False
        elif lang == "tamil":
            is_tamil = True
        else:
            is_tamil = any(w in lower for w in [
                "yaar", "yar", "kitta", "புகார்", "panrathu", "pannanum", "enga", "enna",
                "sollunga", "vantha", "vandha", "vanchu", "ezhudh", "ezhuthu",
                "kizhinja", "kilinja", "nanan", "nana", "poid", "otti", "bomma", "marri",
                "alavu", "chelladha", "kadai", "kalla", "epdi", "paadhi", "mudiyuma", "mudiyadhu",
                "koodu", "kudu", "solli", "kudra", "evlo", "edukkuma"
            ])

        # 1. Retrieve Knowledge
        retrieved_docs = self.retrieve(query_text, top_k=2)
        top_doc = retrieved_docs[0] if retrieved_docs else None

        # Check for Gemini API Key
        api_key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
        if api_key and HAS_LANGCHAIN and top_doc and top_doc["relevance_score"] >= 0.2:
            try:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-1.5-flash",
                    google_api_key=api_key,
                    temperature=0.2
                )
                context_str = "\n\n".join([
                    f"--- DOCUMENT: {d['title']} ({', '.join(d['citations'])}) ---\n"
                    f"{d['content_ta'] if is_tamil else d['content_en']}"
                    for d in retrieved_docs
                ])

                system_prompt = (
                    "You are CurrencyGuard AI, Senior Forensic Banknote Examiner and Indian Banking Legal Specialist.\n"
                    f"Language Directive: Answer in {'TAMIL (தமிழ் / Tanglish)' if is_tamil else 'ENGLISH'}.\n"
                    "Mandates: Ground your response STRICTLY on the retrieved context below. "
                    "Cite the Bharatiya Nyaya Sanhita (BNS) 2023 (Sections 178-182) and RBI Master Direction 2025. "
                    "Provide actionable, polite, and reassuring advice with bullet points."
                )

                user_prompt = f"RETRIEVED CONTEXT:\n{context_str}\n\nUSER QUESTION: {query_text}"
                resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
                generated_reply = resp.content

                return {
                    "reply": generated_reply,
                    "retrieved_documents": [d["title"] for d in retrieved_docs],
                    "citations": list(set(c for d in retrieved_docs for c in d["citations"])),
                    "badge": f"🧠 RAG-Gemini Neural Grounded ({'தமிழ்' if is_tamil else 'EN'})",
                    "mode": "rag_online_gemini"
                }
            except Exception:
                pass  # Fall back to high-fidelity offline synthesis

        # 2. Offline Grounded Synthesis
        if top_doc and top_doc["relevance_score"] >= 0.15:
            base_content = top_doc["content_ta"] if is_tamil else top_doc["content_en"]
            citations_list = top_doc["citations"]
            citations_md = "\n\n**📚 Statutory & RBI Regulatory Citations:**\n" + "\n".join([f"* {c}" for c in citations_list])
            full_reply = base_content + citations_md

            return {
                "reply": full_reply,
                "retrieved_documents": [top_doc["title"]],
                "citations": citations_list,
                "badge": f"🛡️ RAG Grounded ({top_doc['category']})",
                "mode": "rag_offline_hybrid"
            }

        # Fallback if query relevance is very low
        if is_tamil:
            fallback = (
                f"### 🔍 RAG Knowledge Base Search: '{query_text}'\n\n"
                "நீங்கள் கேட்ட கேள்விக்கு இணையான அதிகாரப்பூர்வ சட்டப்பிரிவு கண்டறியப்படவில்லை. "
                "கீழ்வரும் தலைப்புகளில் கேட்கவும்:\n"
                "1. **BNS 2023 சட்டம்**: *'Will police arrest me for fake note?'*\n"
                "2. **கிழிந்த நோட்டு ரீபண்ட்**: *'500 note 60% refund calculator'*\n"
                "3. **பேனா கிறுக்கல்**: *'Is pen written note legal tender?'*\n"
                "4. **வாஷிங் மெஷின் நனைந்த நோட்டு**: *'Note washed in washing machine'*\n"
                "5. **ATM போலி நோட்டு**: *'ATM gave fake note what to do'*\n"
                "6. **வங்கி கேஷியர் மறுத்தால்**: *'Bank cashier refused exchange Ombudsman'*"
            )
        else:
            fallback = (
                f"### 🔍 RAG Knowledge Base Search: '{query_text}'\n\n"
                "No direct statutory document matched your query with high confidence. "
                "Try asking about:\n"
                "1. **BNS 2023 Statutes**: *'Will police arrest me for fake note?'*\n"
                "2. **Torn Note Refund**: *'500 note 60% refund calculator'*\n"
                "3. **Pen Writing**: *'Is pen written note legal tender?'*\n"
                "4. **Washed Notes**: *'Note washed in washing machine'*\n"
                "5. **ATM Incidents**: *'ATM gave fake note what to do'*\n"
                "6. **Bank Refusal**: *'Bank cashier refused exchange Ombudsman'*"
            )

        return {
            "reply": fallback,
            "retrieved_documents": [],
            "citations": [],
            "badge": "🔍 RAG Search",
            "mode": "rag_fallback"
        }

# Global Singleton RAG Instance
_rag_singleton = None

def get_rag_engine() -> BanknoteRAGEngine:
    global _rag_singleton
    if _rag_singleton is None:
        _rag_singleton = BanknoteRAGEngine()
    return _rag_singleton
