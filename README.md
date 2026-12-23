# Lantern

Ask a question about anything on your Windows screen. Lantern answers and draws circles around the things you need.

It starts in **Point** mode, where it only looks and points. Switch to **Click** mode and it clicks and types for you.

This is version 1.4. It runs on Windows only.

## What it does

- Press **Ctrl+Shift+Space**, ask a question, and get a short answer with labelled circles on your screen.
- Uses **Claude** (online, paid per question) or a **local model** on your own PC (free and private).
- Takes questions by keyboard or by voice, and can read the answers aloud.
- Does small tasks for you in Click mode, and asks before risky steps.
- Fills in forms with details you saved.
- Keeps a history of your conversations, so you can search them and carry on later.
- Gives short answers, or longer ones if you switch that on in Settings, **AI**.
- Opens as a bar, or as a floating lantern with four looks.

## Install

1. Install 64-bit [Python](https://www.python.org/downloads/windows/) 3.10 or newer.
2. On this page, click **Code**, then **Download ZIP**. Unzip it somewhere permanent.
3. Double-click `start.bat`. The first run downloads what Lantern needs, so it takes a few minutes.
4. A street lamp icon appears near the clock. Right-click it for Settings and Quit.
5. Open Settings, then **AI**, and set up Claude, a local model, or both.

If the voice add-ons can't be installed, for example because your Python version is too new for them, Lantern still starts without them.

### Connect Claude

1. Create a key on the [Claude API keys page](https://platform.claude.com/keys/api-keys). The API needs its own credit. A Claude subscription doesn't pay for it by itself.
2. Paste the key in Settings, **AI**, and click **Save key**. Lantern checks it before saving.

Everyone should use their own key. Never put a key in `start.bat`, in the code, or in a GitHub issue.

### Connect a local model

You need a good graphics card and a model that can see images.

- **LM Studio:** download a vision model such as Qwen3-VL 8B, then turn on the server in the Developer tab. Keep port 1234 and leave "Serve on Local Network" off.
- **Ollama:** run `ollama pull qwen3-vl:8b-instruct`. The download is about 6 GB.

Click **Check connection** in Settings, **AI**, then pick **Local** next to the question box. If both are running, Lantern uses LM Studio.

## Use it

| To do this | Do this |
| --- | --- |
| Ask | Press Ctrl+Shift+Space, type, press Enter |
| Ask by voice | Click the microphone and speak. It sends when you stop talking |
| Push to talk | Hold the round mic button on the lantern, or a key you pick in Settings, Voice |
| Follow up | Ask again in the same place |
| Hear the answer | Press the speaker button |
| Let Lantern do it | Click **Point** to switch to **Click**, then say what to do |
| Find an old conversation | Click the clock |
| Close, or stop Click mode | Press Esc, from any app |

If the shortcut is taken, Lantern tries others. Hover over the icon near the clock to see which one it got.

## Click mode

Click **Point** to switch to **Click**. The flame turns blue. Then tell Lantern what to do. After a restart it is always back in Point mode.

- **Esc stops it at once, from any app.** Try **Test Esc** in Settings, **Click**, before your first task.
- It asks for your OK before it sends, deletes, buys or installs something, closes unsaved work, or when it isn't sure. This check can miss things, so stay and watch.
- It doesn't type into password boxes, and it asks whether to go on after every 20 steps.
- It works on one screen at a time, waits while you move the mouse, and can't use windows that run as administrator.
- **Skip all OKs** in Settings, **Click**, turns the asking off. Then only Esc stops it. It is off by default.

Claude is more accurate here but costs more, because it gets a new screenshot as it works. A local model is free, but slower and less accurate, and it can't drag things.

## Forms and your details

Settings, **Me** holds your name, emails, phones, addresses and anything else that forms ask for. Fill in only what you like, and mark one email as the default. Don't put passwords or card numbers there.

In Click mode, open a form and say "fill in this form". Lantern uses the email you name, or the one that clearly fits, or else the default. Boxes it has no detail for stay empty. It asks before it sends the form, unless **Skip all OKs** is on.

## History

Click the clock, or right-click the street lamp icon and pick History. You can search, read and delete old conversations. **Continue** takes a new screenshot and carries on where you stopped.

History is on by default. You can switch it off or delete all of it in Settings, **General**.

## How it works

1. When you press the shortcut, Lantern takes a picture of the monitor your mouse is on. A follow-up takes a new picture.
2. It sends the picture and your question to Claude or to your local model. Follow-ups include earlier questions and answers from the same conversation: up to 10 for Claude, and 3 for a local model.
3. The model replies with a short answer and the position of each thing worth marking.
4. Lantern converts those positions to your screen and draws the circles in a see-through layer on top. In the lantern style, a light flies to each circle in order.

In Click mode it repeats a loop: look at the screen, choose the next step, do it, and look again. Lantern checks each step itself too, and asks you if a button looks risky, whatever the AI thinks.

Very wide screens are sent to a local model as two overlapping halves, so small text stays readable.

Voice questions are turned into text by Whisper on your PC. Answers are read by a Windows voice or by a natural voice you download, also on your PC.

Everything is in one file, `lantern.py`. `start.bat` creates a private Python environment in `.venv` and starts it.

## Your key

- The Claude key is stored in **Windows Credential Manager**, under "Lantern Claude API key". It isn't written to the Lantern folder or the settings file.
- Lantern sends it only to the Claude API, over https, and refuses redirects so it can't be passed on to another site.
- After saving, Lantern clears the key from your clipboard.
- **Remove** in Settings deletes it from your PC. To cancel the key itself, delete it on the API keys page.
- Other programs running under your Windows account could still read it. Set a spending limit or an end date on the key.

Lantern can also read a key from the `ANTHROPIC_API_KEY` environment variable. The saved key is used first.

## What gets sent where

| What | Where it goes |
| --- | --- |
| Question and screenshots, using Claude | Anthropic. A picture shows the **whole monitor**. Click mode sends new ones as it works |
| Earlier questions and answers in a conversation | The AI you ask next. Claude gets them even if a local model gave the answers |
| Your saved details | The AI gets your first name, your "About me" text and the names of the rest, such as "Work email". Lantern types the values itself |
| Question and screenshots, using Local | LM Studio or Ollama on your own PC |
| Your voice | Nowhere. It becomes text on your PC, and that text is then sent like a typed question |
| Web search words, if you say yes | Anthropic, which runs the search |
| Setup and voice downloads | Fetched from PyPI, Hugging Face and GitHub |

Claude can still see your details once they are filled in on the screen, because it gets screenshots. Anything you type in a question is sent as you typed it.

Lantern doesn't save screenshots to disk. Close anything private before you ask Claude, such as passwords, messages or other people's data.

### What is kept on your PC

None of this is in the Lantern folder, so you can share that folder safely.

| What | Where | Protection |
| --- | --- | --- |
| Settings | `%APPDATA%\Lantern` | Plain text |
| Your details | `%LOCALAPPDATA%\Lantern\details.bin` | Encrypted by Windows for your account. Programs you run could still open it |
| History | `%LOCALAPPDATA%\Lantern\history` | **Plain text.** Anyone using your Windows account can read it |
| Voices and speech models | `%LOCALAPPDATA%\Lantern\voice` | Not private |

### Web search

When Claude needs newer information, Lantern shows the search words and asks first. You can answer with the buttons, by typing, or by voice. There are at most three searches per question. Each costs about 1 cent, plus the cost of reading the results. You can turn this off in Settings, **AI**.

## Known limits

- Answers can be wrong, and circles can land in the wrong place. Check before you click anything important.
- Click mode can click the wrong thing, and its safety checks aren't perfect. Don't leave it alone with anything that matters.
- Form filling can go wrong on some sites, for example with drop-down lists and date pickers. Check a form before you send it.
- Click mode with a local model hasn't been tried much. Claude is the safer choice.
- Local models can be slow, and are less accurate with many circles.
- It looks at one monitor at a time. Setups with several monitors have only been tested in simulation.
- Web search is new and hasn't been confirmed in everyday use on Windows.
- There is no installer and no automatic update. To update, quit Lantern, replace the files and run `start.bat`. Your settings stay.

## Third-party parts

None of these are included in this repository. They are downloaded to your PC, under their own licenses.

| Part | Used for | License |
| --- | --- | --- |
| [PySide6](https://pypi.org/project/PySide6/) | Windows and drawing | LGPL-3.0, or GPL |
| [pywhispercpp](https://pypi.org/project/pywhispercpp/) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Speech to text | MIT |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Running the natural voices | Apache-2.0 |
| [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) voices | Reading aloud, optional | Apache-2.0 |
| Supertonic voices | Reading aloud, optional | OpenRAIL, which has rules on how the voices may be used |

Lantern is an independent project. It isn't made or endorsed by Anthropic.
