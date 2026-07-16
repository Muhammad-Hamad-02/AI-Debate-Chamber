// --- PRODUCTION LOGIC (CONNECTS TO BACKEND) ---
let currentTopic = "";
let lastSpeaker = null;
let lastMessage = "";
let currentRound = 1;

// Debate transcript buffers, used to build the final ML Judge request
let advocateTranscript = [];
let challengerTranscript = [];

// Timer state
let timeRemaining = 300; // default 5 minutes, overridden by durationInput
let timerInterval = null;
let debateEnded = false;

const topicInput = document.getElementById('topicInput');
const durationInput = document.getElementById('durationInput');
const startBtn = document.getElementById('startBtn');
const feedA = document.getElementById('feedA');
const feedB = document.getElementById('feedB');
const clock = document.getElementById('clock');
const roundCounter = document.getElementById('roundCounter');

const displayTopic = document.getElementById('displayTopic');
const networkStatus = document.getElementById('networkStatus');
const statusText = document.getElementById('statusText');
const dotA = document.getElementById('dotA');
const dotB = document.getElementById('dotB');
const globalDot = document.getElementById('globalDot');

const API_URL = "http://127.0.0.1:5000/api/debate";
const ML_URL = "http://127.0.0.1:5000/api/machine-learning";

function formatClock(s) {
    const m = String(Math.floor(s / 60)).padStart(2, '0');
    const sec = String(s % 60).padStart(2, '0');
    return `${m}:${sec}`;
}

function startClock() {
    clearInterval(timerInterval);
    clock.textContent = formatClock(timeRemaining);
    clock.classList.remove('danger');

    timerInterval = setInterval(() => {
        timeRemaining--;
        clock.textContent = formatClock(timeRemaining);

        if (timeRemaining <= 60) {
            clock.classList.add('danger');
        }

        if (timeRemaining <= 0) {
            clearInterval(timerInterval);
            clock.textContent = "00:00";
            endDebate();
        }
    }, 1000);
}

function toggleTyping(agent, show) {
    const feed = agent === 'A' ? feedA : feedB;
    const existing = document.getElementById('typingIndicator');

    if (show) {
        if (!existing) {
            const typingHTML = `<div class="typing-wrapper" id="typingIndicator"><div class="typing-indicator"><div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div></div></div>`;
            feed.insertAdjacentHTML('beforeend', typingHTML);
            feed.scrollTop = feed.scrollHeight;
        }
    } else {
        if (existing) existing.remove();
    }
}

function setActive(agent) {
    if (agent === 'A') {
        dotA.classList.add('active');
        dotB.classList.remove('active');
        statusText.textContent = `Agent A generating response... (Round ${currentRound})`;
    } else {
        dotB.classList.add('active');
        dotA.classList.remove('active');
        statusText.textContent = `Agent B generating response... (Round ${currentRound})`;
    }
}

function appendMessage(agent, text, round) {
    toggleTyping(agent, false);

    const div = document.createElement('div');
    div.classList.add('msg', agent === 'A' ? 'msg-adv' : 'msg-chal');
    div.innerHTML = `
        <div class="round-tag">Round ${round} · ${agent === 'A' ? 'Advocate' : 'Challenger'}</div>
        <div class="msg-text">${text}</div>
    `;

    const feed = agent === 'A' ? feedA : feedB;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;

    if (agent === 'A') {
        advocateTranscript.push(text);
    } else {
        challengerTranscript.push(text);
    }
}

function setProcessingState(isLoading) {
    startBtn.disabled = isLoading;
    if (isLoading) {
        topicInput.disabled = true;
        networkStatus.textContent = "COMPUTING";
        networkStatus.style.color = "#eab308";
        networkStatus.style.borderColor = "rgba(234,179,8,0.3)";
    } else {
        networkStatus.textContent = "IDLE";
        networkStatus.style.color = "#8b5cf6";
        networkStatus.style.borderColor = "rgba(139,92,246,0.3)";
    }
}

// AUTOPLAY LOOP: keeps requesting the next turn until the clock runs out
async function playNextTurn() {
    if (debateEnded || timeRemaining <= 0) return;

    const nextAgent = lastSpeaker === 'A' ? 'B' : 'A';
    setActive(nextAgent);
    toggleTyping(nextAgent, true);

    try {
        const response = await fetch(`${API_URL}/next-turn`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                topic: currentTopic,
                last_speaker: lastSpeaker,
                last_message: lastMessage
            })
        });

        const data = await response.json();

        lastSpeaker = data.agent || nextAgent;
        lastMessage = data.message || "";

        appendMessage(lastSpeaker, lastMessage, currentRound);

        if (lastSpeaker === 'B') currentRound++;
        roundCounter.textContent = `Round ${currentRound}`;

        dotA.classList.remove('active');
        dotB.classList.remove('active');

        if (!debateEnded && timeRemaining > 0) {
            setTimeout(playNextTurn, 1500);
        }
    } catch (err) {
        console.error(err);
        statusText.textContent = "Agent failed to respond. Retrying in 3s...";
        toggleTyping(nextAgent, false);
        if (!debateEnded && timeRemaining > 0) {
            setTimeout(playNextTurn, 3000);
        }
    }
}

// END OF DEBATE: call the real ML Judge and populate the overlay
async function endDebate() {
    if (debateEnded) return;
    debateEnded = true;

    toggleTyping('A', false);
    toggleTyping('B', false);
    dotA.classList.remove('active');
    dotB.classList.remove('active');
    globalDot.classList.remove('live');
    statusText.textContent = "Debate concluded. ML Judge computing verdict...";

    try {
        const response = await fetch(`${ML_URL}/evaluate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                advocate_turns: advocateTranscript,
                challenger_turns: challengerTranscript
            })
        });

        const data = await response.json();
        if (data.error) throw new Error(data.error);

        const sA = data.advocate_score;
        const sB = data.challenger_score;

        document.getElementById('scoreA').textContent = sA + ' / 10';
        document.getElementById('scoreB').textContent = sB + ' / 10';
        document.getElementById('barA').style.width = (sA * 10) + '%';
        document.getElementById('barB').style.width = (sB * 10) + '%';

        document.getElementById('verdictBox').innerHTML = `
            <strong>Winner: ${data.winner}</strong><br/><br/>
            The SciKit-Learn RandomForestRegressor analyzed ${advocateTranscript.length + challengerTranscript.length}
            arguments across ${currentRound} rounds using word count, vocabulary complexity, sentiment polarity,
            and rhetorical emphasis (exclamations) as features.
        `;

        const metrics = data.training_metrics || {};
        document.getElementById('judgeMetrics').innerHTML = `
            <div class="metric"><div class="label">Model Used</div><div class="val">RandomForestRegressor</div></div>
            <div class="metric"><div class="label">Features Extracted</div><div class="val">Word Count · Complexity · Sentiment</div></div>
            <div class="metric"><div class="label">Mean Squared Error</div><div class="val">${metrics.mse ?? 'N/A'}</div></div>
            <div class="metric"><div class="label">R² Accuracy</div><div class="val">${metrics.r2_score ?? 'N/A'}</div></div>
        `;

        document.getElementById('judgeOverlay').style.display = 'flex';
    } catch (err) {
        console.error("ML evaluation failed:", err);
        statusText.textContent = "ML Judge evaluation failed - check the Flask server console.";
        alert("Could not reach the ML Judge endpoint. Is app.py still running?");
    }
}

// START BUTTON
startBtn.addEventListener('click', async () => {
    const topic = topicInput.value.trim();
    if (!topic) return alert("Please enter a custom topic first.");

    const minutes = Math.max(2, parseFloat(durationInput.value) || 5);
    timeRemaining = Math.round(minutes * 60);
    debateEnded = false;
    advocateTranscript = [];
    challengerTranscript = [];

    currentTopic = topic;
    displayTopic.textContent = `"${topic}"`;
    feedA.innerHTML = '';
    feedB.innerHTML = '';
    currentRound = 1;
    roundCounter.textContent = `Round ${currentRound}`;

    setProcessingState(true);
    globalDot.classList.add('live');
    startClock();

    setActive('A');
    toggleTyping('A', true);

    try {
        const response = await fetch(`${API_URL}/start`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ topic: currentTopic })
        });

        const data = await response.json();
        if (data.error) throw new Error(data.error);

        lastSpeaker = "A";
        lastMessage = data.message || "";

        appendMessage(lastSpeaker, lastMessage, currentRound);

        setProcessingState(false);
        dotA.classList.remove('active');
        statusText.textContent = "Debate running automatically until the clock hits 00:00...";

        setTimeout(playNextTurn, 1500);

    } catch (err) {
        console.error("Backend connection failed.", err);
        alert("Failed to connect to the AI Backend Python Server on port 5000! Is `python app.py` running?");
        setProcessingState(false);
        globalDot.classList.remove('live');
        toggleTyping('A', false);
        clearInterval(timerInterval);
    }
});