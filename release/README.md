# Maya 1.0

Maya is an AI assistant that runs on your own computer. It chats, plans goals, fixes code, reads documents and makes learning plans. Nothing goes online unless you choose Online or Hybrid.

## What you need

- Windows 11.
- An NVIDIA graphics card with a recent driver. Without one, Maya runs on the processor and is slow.
- An AI model in Maya's own format, **or** an API key, **or** your own model server. No model is included.

## Start

1. Keep this folder together, and double-click **Start Maya.cmd**. Windows may warn about an unknown publisher, because this version is not signed.
2. Create the first account. *Office* is for teams, and the first office account is the administrator. *Personal* is for one person.
3. Answer three questions: what is on this computer, whether you have a key or a server, and where AI should run. You can skip all three.

Maya is then in the tray, near the clock. Click the icon to open the window again, or right-click it to quit.

## Models

- Choose your models folder on the setup page, then press **Use** next to a model.
- To download one: **Settings → Models**. The size is shown first, and nothing downloads until you press Download. A GGUF file must then be converted: press **Convert a GGUF file**.
- A small model answers fast, but makes more mistakes. When Maya can't check an answer, it says "Not checked".

## Speech, Python tests and documents

These need a Python that you install yourself. Maya installs nothing.

| For | Python packages |
|---|---|
| Talking to Maya | `torch`, `transformers`, `numpy`, and a Whisper model folder |
| Reading PDF, Word and Excel files | `PyMuPDF`, `python-docx`, `openpyxl` |
| Testing Python code | none |

JavaScript tests use your own Node.js, if it is installed.

## Where your data is

Everything is in `%LOCALAPPDATA%\maya`: accounts, chats, goals, files and encrypted API keys. Delete that folder to remove it all.

`setup.example.json` shows the setup file. You don't need it, because the setup page writes the real one (`%LOCALAPPDATA%\maya\setup.json`).

## If something goes wrong

- **Maya doesn't open:** another copy may be running. Look for its tray icon.
- **"No model is loaded":** choose one in **Settings → Models**.
- **Anything else:** look in `%LOCALAPPDATA%\maya\maya.log`.
- **Esc** stops Maya at once: speech, answers and computer control.
