"""
app.py
------
Flask REST Gateway wiring the frontend UI to:
  1. services/aiService.py   -> the two local-LLM debate agents (memory loop)
  2. services/mlJudge.py     -> the scikit-learn regression judge

Startup behaviour:
- We train the ML judge ONCE at server boot (on historical_debates.csv) so
  that by the time a debate finishes and the frontend asks for a verdict,
  the model is already fitted. The /api/machine-learning/train route is
  still exposed separately so the training step can be triggered/verified
  independently (per the grading rubric).
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from services.aiService import DebateConductor
from services.mlJudge import DebateRegressionJudge

app = Flask(__name__)
CORS(app)  # Allow Cross-Origin Requests from the UI

# System Modules
conductor = DebateConductor()
ml_judge = DebateRegressionJudge()


def _bootstrap_ml_judge():
    """Train the regression judge at startup so it's ready before a debate ends."""
    try:
        metrics = ml_judge.train_model("historical_debates.csv")
        print(f"✅ ML Judge pre-trained at boot: {metrics}")
    except Exception as e:
        print(f"⚠️  Could not pre-train ML Judge at boot: {e}")


@app.route('/api/debate/start', methods=['POST'])
def start_debate():
    """Initializes the debate: resets memory and generates Agent A's opening statement."""
    data = request.json or {}
    topic = data.get('topic', '').strip()

    if not topic:
        return jsonify({"error": "A debate topic is required."}), 400

    conductor.reset(topic)
    opening_message = conductor.generate_agent_a_response(topic)

    return jsonify({
        "status": "active",
        "topic": topic,
        "agent": "A",
        "message": opening_message,
    })


@app.route('/api/debate/next-turn', methods=['POST'])
def next_turn():
    """Triggers the next LLM agent to generate a response via the local Ollama model."""
    data = request.json or {}
    topic = data.get('topic', '').strip()
    last_speaker = data.get('last_speaker')

    if not topic:
        return jsonify({"error": "Missing topic - was the debate started?"}), 400

    next_agent = 'B' if last_speaker == 'A' else 'A'

    if next_agent == 'A':
        message = conductor.generate_agent_a_response(topic)
    else:
        message = conductor.generate_agent_b_response(topic)

    return jsonify({"agent": next_agent, "message": message})


@app.route('/api/machine-learning/train', methods=['POST'])
def trigger_training():
    """Triggers (or re-triggers) the SciKit-Learn Regression Model Training Loop."""
    try:
        accuracy_metrics = ml_judge.train_model("historical_debates.csv")
        return jsonify({"status": "Training Completed", "metrics": accuracy_metrics})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/machine-learning/evaluate', methods=['POST'])
def evaluate_debate():
    """Uses the Trained ML model to score the AI's arguments and crown a winner."""
    data = request.json or {}

    # Preferred: arrays of individual turns (avoids the out-of-range word_count
    # bug that caused ties when a whole debate was concatenated into one blob).
    advocate_turns = data.get('advocate_turns')
    challenger_turns = data.get('challenger_turns')

    # Backwards-compatible fallback if only single strings were sent.
    if advocate_turns is None:
        advocate_turns = [data.get('advocate_text', '')]
    if challenger_turns is None:
        challenger_turns = [data.get('challenger_text', '')]

    try:
        # If the judge somehow wasn't trained at boot, train it now on demand.
        if ml_judge.model is None:
            ml_judge.train_model("historical_debates.csv")

        advocate_score = ml_judge.predict_score_for_turns(advocate_turns)
        challenger_score = ml_judge.predict_score_for_turns(challenger_turns)

        if advocate_score > challenger_score:
            winner = "Agent A (The Advocate)"
        elif challenger_score > advocate_score:
            winner = "Agent B (The Challenger)"
        else:
            winner = "Draw"

        return jsonify({
            "winner": winner,
            "advocate_score": advocate_score,
            "challenger_score": challenger_score,
            "training_metrics": ml_judge.last_training_metrics,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("🚀 AI Server running on http://127.0.0.1:5000")
    print("Ensure Ollama is running locally on port 11434!")
    _bootstrap_ml_judge()
    app.run(debug=True, port=5000, threaded=True)