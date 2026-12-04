# Seekho Maths Tutor

A web app for Class 10 maths. Upload a photo of a question and your handwritten working. The tutor reads it, finds the **first line where your working went wrong**, highlights that line on your photo, and then helps you fix it yourself with hints. It does not just give you the answer.

It runs on your own computer and uses Google's Gemini AI. A free Gemini key is enough to try it.

---

## What you need

- A computer running Windows, macOS or Linux
- An internet connection
- **Python 3.11 or newer** (step 1 explains how to check)
- A **free Gemini API key** from Google (step 3 explains how to get one)

Setting it up the first time takes about 10 minutes.

---

## Step 1: Check that Python is installed

Open a terminal:

- **Windows:** press the Windows key, type `cmd`, then press Enter.
- **macOS:** press Cmd + Space, type `Terminal`, then press Enter.
- **Linux:** open your Terminal app.

Type this and press Enter:

| Windows | macOS / Linux |
|---|---|
| `python --version` | `python3 --version` |

If it shows **Python 3.11** or higher (for example `Python 3.12.4`), go to step 2.

If you see an error or an older version, install Python from [python.org/downloads](https://www.python.org/downloads/):

- **Windows:** on the first screen of the installer, tick **"Add python.exe to PATH"** before clicking Install.
- After installing, **close the terminal and open a new one**, then check the version again.

---

## Step 2: Download the project

**Option A, with Git:**

```bash
git clone https://github.com/Abhinav4305/Math_tutor.git
cd Math_tutor
```

**Option B, without Git:**

1. On the GitHub page, click the green **Code** button, then **Download ZIP**.
2. Unzip the file.
3. In the terminal, go into the unzipped folder. Type `cd` and a space, drag the folder into the terminal window, then press Enter.

From now on, run every command **inside this project folder**.

---

## Step 3: Get a free Gemini API key

1. Go to [aistudio.google.com/apikey](https://aistudio.google.com/apikey) and sign in with a Google account.
2. Click **Create API key**.
3. Copy the key and keep it somewhere safe. Do not share it or post it online.

---

## Step 4: Set up the project (one time only)

Run these commands one at a time, pressing Enter after each.

**Windows (Command Prompt):**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

What these do:

1. **Create an environment:** a private Python environment for this project, in a folder called `.venv`.
2. **Activate it:** your terminal line now starts with `(.venv)`.
3. **Install packages:** this takes a minute or two.
4. **Create your settings file:** a file called `.env`.

### Add your key to the `.env` file

Open the `.env` file in the project folder with any text editor (Notepad, TextEdit, VS Code).

- The file name starts with a dot, so it may be hidden. On macOS press **Cmd + Shift + .** in Finder to show hidden files. On Windows, in File Explorer, choose **View → Show → Hidden items**.

Find this line:

```
GEMINI_API_KEY=your-key-here
```

Replace `your-key-here` with the key you copied, with no spaces or quotes:

```
GEMINI_API_KEY=AQ.abc123...
```

Save the file. Put your key **only** in `.env`, never in `.env.example`. `.env` is kept out of Git, so your key is never uploaded.

---

## Step 5: Start the tutor

In the project folder, activate the environment and start the server.

**Windows:**

```bat
.venv\Scripts\activate
python run.py
```

**macOS / Linux:**

```bash
source .venv/bin/activate
python run.py
```

When you see a line like `Uvicorn running on http://127.0.0.1:8000`, open your web browser and go to:

### http://localhost:8000

**Leave the terminal open** while you use the tutor. To stop it, click in the terminal and press **Ctrl + C**.

**Next time,** you only need step 5: open a terminal in the project folder, activate, and run `python run.py`.

---

## Step 6: Use the tutor

1. **Upload your photos.** Click **📷 Take a photo** or **🖼️ Choose from gallery**. Add one photo of the question and your working, or several (for example, one of the question and one of your working). Then click **Read my work →**.
   - No handwriting at hand? Upload one of the two example photos in the project's `samples` folder.
2. **Check what it read.** The tutor shows your working line by line under **"Is this what you wrote?"**. It deliberately keeps your mistakes. Correct only places where it **misread** your handwriting, then click **Yes, check my work →**.
3. **See where it went wrong.** The first wrong line is highlighted in red on your photo. Lines that carry the same mistake forward are shaded in yellow.
4. **Fix it in the chat.** Type the corrected line in the reply box and click **Send**, for example `x = (5 ± 1)/2 because -b = 5`.
   - You can also attach a photo of your new working with the 📎 button.
   - Do not go back and edit your working: the fix goes in the chat.
5. **Ask for help when you're stuck.** Use **I don't understand**, **Give me a hint** or **Why?**, or just type your question.
   - The **Hint level** bar above the chat shows how much help you have had so far: Locate → Focus → Concept → Example → Show step. It moves on its own; you do not click it.
6. **Finish.** When your final answer is correct, the tutor congratulates you and shows a rule to remember. Click **New question** to start again.

**Other controls:**

- **Reply in** (top right): switch the tutor's language between English, Hinglish and हिंदी at any time.
- **✎ Edit what I wrote:** use this only if the tutor misread your handwriting. It checks your working again from the start.

**How long it takes:** about 3 seconds to read a photo, about 10 seconds to find the mistake, and about 7 seconds per chat reply.

---

## Troubleshooting

| What you see | What to do |
|---|---|
| `python` or `python3` is "not recognized" / "command not found" | Install Python (step 1). On Windows, reinstall with "Add python.exe to PATH" ticked, then open a **new** terminal. |
| Errors during `pip install` | Check you have **Python 3.11 or newer** (`python --version`). Make sure `(.venv)` appears at the start of the terminal line; if not, run the activate command from step 4 again. |
| `No module named ...` when starting | The environment is not active. Run the activate command, then `python run.py` again. |
| The page says **"The tutor isn't set up yet"** | The key is missing or wrong. Check the `GEMINI_API_KEY=` line in `.env` (step 4), save, then stop the server (Ctrl + C) and start it again. The terminal also prints a line explaining what was rejected. |
| **"The tutor is very busy right now"** | The free Gemini key allows about **15 requests per minute and 500 per day**; one session uses about 10–15. Wait a minute and try again. If the daily limit is used up, it resets at midnight US Pacific time (12:30 or 13:30 in India, depending on the season), or you can use a different key. |
| `address already in use` | Something else is using port 8000. Add the line `PORT=8001` to `.env`, restart, and open http://localhost:8001 instead. |
| On Windows PowerShell: "running scripts is disabled" when activating | Use Command Prompt (`cmd`) instead of PowerShell, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again. |
| The highlight is on the wrong line | The position is estimated from the photo. The numbered list next to the photo is always correct; go by that. A straight, well-lit photo helps. |

---

## Known limitations

- **Free key limits:** a free Gemini key covers about one student at a time and 40–60 problems a day. For a class, enable billing on the Google account behind the key.
- **Speed:** each chat reply takes a few seconds, because two AI steps run one after the other (one checks your answer, the other writes the hint without knowing the answer).
- **Testing:** accuracy was measured on generated notebook pages, not on lots of real handwriting. Messy or dark photos may be misread, so check the transcript before confirming.
- **No saved history:** lessons are kept only while the server runs. Restarting it ends any lesson in progress.
- **Proofs and diagrams:** these cannot be double-checked by the maths checker, so for them the tutor relies on the AI alone.

---

## Optional extras

### Use it from your phone (same Wi-Fi)

1. Add the line `HOST=0.0.0.0` to `.env` and restart the server.
2. Find your computer's local IP address. On Windows run `ipconfig`; on macOS run `ipconfig getifaddr en0`. It looks like `192.168.1.23`.
3. On your phone, open `http://<that address>:8000`, for example `http://192.168.1.23:8000`.

Only do this on a network you trust (home, not public Wi-Fi), because anyone on the same network can then open the tutor.

### Change settings

All settings are in `.env`; each has a short explanation in `.env.example`. You only need the key. The others include:

- the Gemini model (`SEEKHO_MODEL`)
- how much the AI "thinks" at each stage (`SEEKHO_EFFORT_...`)
- the port (`PORT`)

Restart the server after changing anything.

### Run the automated tests (for developers)

These need no API key and use no quota. The test tools were installed in step 4, so with the environment active just run:

```bash
pytest -q
```

### What is in the folders

```
app/        the server: reads photos, finds mistakes, runs the tutor chat
static/     the web page (HTML, CSS, JavaScript)
samples/    two example notebook photos you can upload
tests/      automated tests
scripts/    a tool that generates the example photos
docs/       a report from earlier stress testing
run.py      starts the server
```
