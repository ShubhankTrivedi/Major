import os
import re

from disease_guide import get_disease_guide
from eye_guide import get_eye_guide

try:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    HAS_LANGCHAIN = True
except Exception:
    HAS_LANGCHAIN = False


class SkinCareChatbot:
    def __init__(self) -> None:
        api_key = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
        self.model = None
        if HAS_LANGCHAIN and api_key:
            self.model = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                google_api_key=api_key,
                temperature=0.4,
            )

    def _context_text(self, context: dict) -> str:
        analysis = context.get("analysis") or {}
        location = context.get("location") or {}
        doctors = context.get("last_doctors") or []

        if analysis:
            top = analysis.get("top_predictions") or []
            top_text = ", ".join([f"{item['disease']} ({item['confidence']}%)" for item in top[:3]])
            analysis_text = (
                f"Last analysis result: {analysis.get('predicted_disease')} "
                f"(confidence: {analysis.get('confidence')}%, risk: {analysis.get('risk_level')}). "
                f"Top predictions: {top_text}."
            )
        else:
            analysis_text = "No image analysis has been done yet."

        if location:
            location_text = (
                f"Stored location context: city={location.get('city') or 'NA'}, "
                f"state={location.get('state') or 'NA'}, lat={location.get('latitude')}, "
                f"lon={location.get('longitude')}, radius_km={location.get('radius_km')}."
            )
        else:
            location_text = "No location context stored yet."

        if doctors:
            doctors_text = "Recent doctor suggestions: " + ", ".join(doctors[:5]) + "."
        else:
            doctors_text = "No doctor suggestions have been fetched yet."

        return f"{analysis_text}\n{location_text}\n{doctors_text}"

    def _intent_reply(self, user_message: str, context: dict) -> str:
        text = user_message.lower().strip()
        text = re.sub(r"\s+", " ", text)
        tokens = set(re.findall(r"[a-z]+", text))

        analysis = context.get("analysis") or {}
        disease = analysis.get("predicted_disease", "")
        modality = analysis.get("modality", "skin")
        guide = (get_eye_guide(disease) if modality == "eye" else get_disease_guide(disease)) if disease else None
        history = context.get("history") or []
        location = context.get("location") or {}
        doctors = context.get("last_doctors") or []
        specialist = "ophthalmologist" if modality == "eye" else "dermatologist"
        scan_text = "eye image" if modality == "eye" else "skin image"

        if ("hi" in tokens) or ("hello" in tokens) or ("hey" in tokens) or ("good morning" in text) or ("good evening" in text):
            if disease:
                return (
                    f"Hi. I can help with your {disease} scan result. Ask about next steps, home care, warning signs, "
                    "or doctor follow-up in your area."
                )
            return f"Hi. Upload an {scan_text} first, then I will guide you step-by-step based on the result."

        if any(w in text for w in ["thank", "thanks"]):
            return "You're welcome. If you want, I can now summarize your action plan in 3 clear steps."

        if any(w in text for w in ["summary", "summarize", "plan", "what now", "next"]):
            if not disease or not guide:
                return "I need a scan result first. Upload an image, then I will give a personalized plan."
            user_turns = len([m for m in history if m.get("role") == "user"])
            summary_variants = [
                (
                    f"Action plan for {disease}: 1) {guide['immediate_steps'][0]} 2) {guide['home_care'][0]} "
                    f"3) {guide['when_to_see_doctor'][0]}"
                ),
                (
                    f"Here is your next-step plan: First, {guide['immediate_steps'][0]}. "
                    f"Then continue with {guide['home_care'][1]}. Finally, {guide['when_to_see_doctor'][0]}"
                ),
                (
                    f"Short plan: Do this now -> {guide['immediate_steps'][1]} | Daily care -> {guide['home_care'][0]} "
                    f"| Follow-up -> {guide['when_to_see_doctor'][0]}"
                ),
            ]
            return summary_variants[user_turns % len(summary_variants)]

        if any(w in text for w in ["home", "remedy", "care", "cream", "lotion"]):
            if not disease or not guide:
                return "For home-care advice, upload an image first so guidance matches your scan result."
            return (
                f"Home care for {disease}: {guide['home_care'][0]} Also: {guide['home_care'][1]} "
                f"Follow your doctor's advice and do not self-medicate without {specialist} guidance."
            )

        if any(w in text for w in ["urgent", "emergency", "danger", "bleeding", "fever", "severe pain"]):
            if disease and guide:
                return (
                    f"Emergency warning signs for {disease}: {guide['emergency_signs'][0]} "
                    "If any are present now, seek urgent in-person care immediately."
                )
            return "If you have bleeding, fever, severe pain, or rapid worsening, go to urgent care immediately."

        if any(w in text for w in ["doctor", "dermatologist", "hospital", "nearby"]):
            if doctors:
                first = doctors[0]
                return (
                    f"Based on your last location ({location.get('city') or 'saved city'}), the nearest suggestion is {first}. "
                    "You can refresh the Nearby Doctors search for updated options."
                )
            if location:
                return (
                    "I have your location context saved. Use Nearby Doctors search once more and I will help prioritize "
                    "which clinic to visit first based on urgency."
                )
            return f"Share city/state in Nearby Doctors and I will help you choose a {specialist} first."

        if not disease:
            return (
                f"I don’t have analysis context yet. Upload an {scan_text} first, then ask me about treatment steps, "
                "home care, danger signs, or doctors."
            )

        if guide:
            # Make replies feel conversational and not repetitive by rotating based on turn count.
            user_turns = len([m for m in history if m.get("role") == "user"])
            variants = [
                (
                    f"From your scan, {disease} is the current top prediction. Immediate step: {guide['immediate_steps'][0]} "
                    f"Then: {guide['when_to_see_doctor'][0]}"
                ),
                (
                    f"Given the {disease} result, focus today on this: {guide['immediate_steps'][0]}. "
                    f"Also monitor for: {guide['emergency_signs'][0]}"
                ),
                (
                    f"For {disease}, a safe approach is: {guide['home_care'][0]} and {guide['home_care'][1]}. "
                    f"If changes continue, follow: {guide['when_to_see_doctor'][0]}"
                ),
            ]
            return variants[user_turns % len(variants)]

        return "Tell me what you need: home care, warning signs, doctor advice, or next-step plan."

    def reply(self, user_message: str, context: dict) -> str:
        if self.model:
            history = context.get("history") or []
            llm_messages = [
                SystemMessage(
                    content=(
                        "You are a skin-health assistant for an AI screening app. Use the provided context "
                        "from image analysis and location. The app supports skin and eye scans. "
                        "Be conversational, ask short clarifying questions when useful, "
                        "give practical steps, include warning signs, and advise in-person specialist follow-up. "
                        "Never claim a definitive diagnosis."
                    )
                ),
                SystemMessage(content=self._context_text(context)),
            ]

            for item in history[-10:]:
                if item.get("role") == "user":
                    llm_messages.append(HumanMessage(content=item.get("content", "")))
                elif item.get("role") == "assistant":
                    llm_messages.append(AIMessage(content=item.get("content", "")))

            llm_messages.append(HumanMessage(content=user_message))

            try:
                response = self.model.invoke(llm_messages)
                content = response.content if isinstance(response.content, str) else str(response.content)
                if content and len(content.strip()) > 10:
                    return content
            except Exception:
                pass

        return self._intent_reply(user_message=user_message, context=context)
