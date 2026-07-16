"""
aiService.py
------------
This module owns all communication with the LOCAL LLM (via Ollama's REST API)
and is responsible for the "Memory Loop" requirement: every time an agent is
asked to speak, it is fed a summary of the debate so far so it can directly
rebut the other side instead of talking in a vacuum.
"""

import requests

MAX_HISTORY_TURNS = 6
REQUEST_TIMEOUT = 90


class DebateConductor:
    def __init__(self):
        self.ollama_url = "http://localhost:11434/api/generate"
        self.debate_history = []
        self.model = "qwen2.5:0.5b"

    def reset(self, topic):
        """Called at the start of every new debate to wipe old memory."""
        self.topic = topic
        self.debate_history = []

    def generate_agent_a_response(self, topic):
        system_prompt = (
            "You are Agent A, 'The Advocate', in a formal debate chamber. "
            "You passionately and logically DEFEND the given topic. "
            "You are confident, persuasive, and back your claims with concrete "
            "reasoning or plausible statistics. You NEVER agree with the "
            "opposing side. Keep your response to 3-5 sentences. "
            "If the opponent has already spoken, directly rebut their most "
            "recent point before making your own."
        )
        user_prompt = self._build_user_prompt(topic, speaking_as="A")
        response_text = self._call_ollama(system_prompt, user_prompt)

        self.debate_history.append({"agent": "A", "text": response_text})
        return response_text

    def generate_agent_b_response(self, topic):
        system_prompt = (
            "You are Agent B, 'The Challenger', in a formal debate chamber. "
            "You passionately and logically ATTACK/CHALLENGE the given topic. "
            "You are skeptical, sharp, and expose weaknesses or risks the "
            "other side glosses over. You NEVER agree with the opposing side. "
            "Keep your response to 3-5 sentences. If the opponent has already "
            "spoken, directly rebut their most recent point before making "
            "your own."
        )
        user_prompt = self._build_user_prompt(topic, speaking_as="B")
        response_text = self._call_ollama(system_prompt, user_prompt)

        self.debate_history.append({"agent": "B", "text": response_text})
        return response_text

    def _build_user_prompt(self, topic, speaking_as):
        recent_turns = self.debate_history[-MAX_HISTORY_TURNS:]

        if not recent_turns:
            history_block = "(This is the opening statement. No prior arguments yet.)"
        else:
            lines = []
            for turn in recent_turns:
                label = "The Advocate (Agent A)" if turn["agent"] == "A" else "The Challenger (Agent B)"
                lines.append(f"{label}: {turn['text']}")
            history_block = "\n".join(lines)

        role_label = "The Advocate (Agent A)" if speaking_as == "A" else "The Challenger (Agent B)"

        return (
            f"Debate topic: \"{topic}\"\n\n"
            f"Transcript so far:\n{history_block}\n\n"
            f"You are {role_label}. Respond now with your next argument."
        )

    def _call_ollama(self, system_prompt, user_prompt):
        payload = {
            "model": self.model,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "options": {"temperature": 0.8, "num_predict": 200},
        }

        try:
            resp = requests.post(self.ollama_url, json=payload, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            text = data.get("response", "").strip()

            if not text:
                return "(Agent generated an empty response.)"

            # Safety net: if Ollama stopped because it hit the num_predict
            # token limit (rather than finishing naturally), the last
            # sentence may be cut off mid-word. In that case, trim back to
            # the last complete sentence-ending punctuation so we never show
            # a half-finished sentence on screen / in the video.
            was_truncated = data.get("done_reason") == "length"
            if was_truncated:
                last_punct = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
                if last_punct != -1:
                    text = text[:last_punct + 1].strip()

            return text if text else "(Agent generated an empty response.)"

        except requests.exceptions.ConnectionError:
            return (
                "[ERROR] Could not reach Ollama at http://localhost:11434. "
                "Is 'ollama serve' running, and did you `ollama pull qwen2.5:0.5b`?"
            )
        except requests.exceptions.Timeout:
            return "[ERROR] Ollama took too long to respond (timeout)."
        except requests.exceptions.RequestException as e:
            return f"[ERROR] Ollama request failed: {e}"