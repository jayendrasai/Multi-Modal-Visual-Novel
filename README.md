# Multi-Modal Visual Novel Engine 📖

A production-ready, interactive "Choose Your Own Adventure" visual novel engine built with **Python 3.10+** and **Streamlit**. It orchestrates:
- 🧠 **Google Gemini (1.5 Flash)**: Acts as a structured narrative director engine returning validated JSON data schemas.
- 🎨 **Pollinations.ai**: Synthesizes real-time, custom AI visuals based on generated scene prompts and user-selected art styles.
- 🔊 **gTTS (Google Text-to-Speech)**: Generates clear narrator voice audio buffers streamable on-demand.

---

## 🚀 System Architecture & Flow

```mermaid
flowchart TD
    A[Player choice / Init] --> B[Gemini 1.5 Flash Engine]
    B --> C{Response Validated?}
    C -->|Yes| D[Parse JSON data]
    C -->|No| E[Self-Correction Recovery Loop]
    E --> B
    D --> F[Download Image from Pollinations.ai]
    D --> G[Generate Voice Bytes via gTTS]
    F --> H[Update Session History & Rerun]
    G --> H
    H --> I[Immersive Glassmorphism UI]
```

### Dynamic UI Loop Mechanism
1. **No Standard Input**: Text inputs are disabled for immersive gameplay. Instead, options returned by the Gemini AI are dynamically parsed.
2. **Deterministic Keys**: Dynamic button keys are generated deterministically using the session history turn index: `f"opt_btn_{history_length}_{option_index}"`. This completely prevents key collision and avoids double-firing.
3. **Session State Storage**: The entire conversation log (story chunks, PIL Image objects, raw gTTS audio bytes, choices made) is persisted in the Streamlit `session_state`.
4. **Immediate Syncing**: Choosing any action triggers `st.rerun()`, forcing Streamlit to update the DOM synchronously and play the narration immediately.

---

## 🛠️ Tech Stack & Dependencies
- **Streamlit** (State control & UI layout)
- **google-generativeai** (Gemini client library)
- **requests** (Synchronous HTTP requests with timeouts for image generation)
- **Pillow** (Image format parsing)
- **gTTS** (Stateless text-to-speech)
- **pytest & pytest-asyncio** (Test runners)

---

## ⚙️ Setup & Installation

1. **Clone the repository** (or navigate to workspace):
   ```bash
   cd /home/sai/Data/projects/mirai/Multi-Modal_Visual_Novel
   ```

2. **Create and Activate Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Environment Variables Config**:
   Copy `.env.example` to `.env` and fill in your OpenRouter API Key:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your key:
   ```
   OPENROUTER_API_KEY=your_openrouter_api_key
   OPENROUTER_API_URL=https://openrouter.ai/api/v1/chat/completions
   STORY_MODEL=google/gemini-2.0-flash-exp:free
   ```
   *Alternatively*, you can configure keys in Streamlit secrets at `.streamlit/secrets.toml`:
   ```toml
   OPENROUTER_API_KEY = "your_openrouter_api_key"
   ```

---

## 🧪 Testing Instructions

### 1. Run Automated Unit Tests
To verify helper functions (cleaning markdown wrappers, parsing JSON schemas, fetching external images, and compiling audio voice narratives):
```bash
venv/bin/pytest test_engine.py -v
```

### 2. Manual Verification Workflow
To launch the game application interface locally:
```bash
venv/bin/streamlit run app.py
```

#### Manual Testing Checklist:
- [ ] **Config Check**: Confirm the app reports `API Key Missing` warning if no key is present.
- [ ] **Start-up Check**: Select a genre (e.g. *Cyberpunk*) and art style (e.g. *Synthwave*), then press **Begin Adventure**. Verify that the initial scene renders containing a visual image and audio playback component.
- [ ] **State Flow**: Click a choice button. Verify that:
  - Visual loading indicator ("Writing the next page...") appears.
  - The turn choice appends as a player transmission banner.
  - The new story block displays, containing the next scene's visual and audio.
  - The old action buttons disappear, and new buttons are rendered exclusively for the latest scene.
- [ ] **Resilience Verification**: Temporarily disconnect from the internet or insert an invalid API key to confirm that error toasts show and default narrative execution handles it without tracebacks.
- [ ] **Restart verification**: Click **Restart Story** in the sidebar. Verify the state resets cleanly back to the configuration page.

---

## 🔄 Development Workflows

### 🛡️ Code Security & Quality Audits
We integrate audit workflows to scan the codebase for potential security concerns:
1. **OWASP Audit Scan**: Scan the code for OWASP Top 10 vulnerabilities, resource leaks, or insecure API calls.
   - Trigger: Run the global script `/audit-this-component` (if configured in system environment).
2. **System Architecture Document Generation**: Automatically draft system maps and Mermaid diagrams visualizing backend structure.
   - Trigger: Run the `/generate-system-architecture` script.

### 🤖 CI/CD Pipeline Workflow
For production deployment, add a GitHub Action workflow file `.github/workflows/ci.yml` that performs:
1. **Linter Check**: Run standard formatting tools (`flake8` or `black`).
2. **Automated Unit Testing**: Execute `pytest` across supported Python runtimes.
3. **Containerization Build Validation**: Confirm the package resolves successfully and can be dockerized.

