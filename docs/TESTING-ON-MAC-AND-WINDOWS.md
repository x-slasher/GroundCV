# Testing GroundCV on a real Mac or Windows PC

GroundCV tailors a Word CV to a job post on your own computer. Its Mac and Windows support is called
"experimental" until a person has checked it on a real computer. You can help by following this list.
You do not need to be a developer. Do the steps in order, and write down anything that fails or is unclear.

## Your privacy

- You may use your own CV, because it stays on your computer. If you prefer not to, use a made-up one.
- **Never send anyone your CV, the job post, the chat or the files GroundCV makes.** Send only the
  filled-in notes from the end of this page.
- Check error text, log files and screenshots for personal text before you share them. Folder names can
  show your user name.

## What you need

| | Mac | Windows |
|---|---|---|
| System | macOS 14 or newer | Windows 11 |
| Processor | Apple chip (M1 or newer) | Intel or AMD |
| Free disk space | 12 GB | 12 GB |
| Memory | 16 GB recommended. With less it may be slow or not start, but your notes are then very useful | The same |
| Install first | [Homebrew](https://brew.sh) and the [Ollama app](https://ollama.com/download) | [Git](https://git-scm.com/download/win) and the [Ollama app](https://ollama.com/download) |

You also need a CV as a `.docx` file and a job post in English. A CV with a sidebar is the best test.

## What the installer adds

It asks before each program and model below, and skips what you already have.

- **Programs:** LibreOffice (makes the PDF), Node.js (builds the web page) and uv (installs the Python
  packages, and Python itself if needed). They come from Homebrew on a Mac and `winget` on Windows.
- **Language models:** two for Ollama (6.6 GB and 0.6 GB) and two small ones (0.7 GB together).
- **GroundCV itself:** packages inside the project folder, a data folder named `.groundcv` in your home
  folder, and an entry that starts GroundCV when you log in. These are added without a separate question.

It also offers an optional "MCP server". Answer no; this test does not need it.

## 1. Install

- [ ] Open Ollama once and leave it running.
- [ ] Get GroundCV. Keep it in your home folder, as below. On a Mac it must not be in Desktop, Documents,
  Downloads or iCloud Drive. On Windows it must not be in OneDrive.

  **Mac**, in Terminal:

  ```bash
  cd ~
  git clone https://github.com/x-slasher/groundcv.git
  cd groundcv
  ```

  **Windows**, in PowerShell from the Start menu (not as administrator):

  ```powershell
  cd ~
  git clone https://github.com/x-slasher/groundcv.git
  cd groundcv
  ```

- [ ] Optional: see every step first, without changing anything.

  **Mac:** `./install.sh --dry-run`

  **Windows:** `powershell -ExecutionPolicy Bypass -File .\install.ps1 -DryRun`

- [ ] Install. Windows may ask for permission when it installs LibreOffice or Node.js.

  **Mac:** `./install.sh`

  **Windows:** `powershell -ExecutionPolicy Bypass -File .\install.ps1`

- [ ] <http://127.0.0.1:8080> opens in your browser and shows GroundCV.

If something fails, see the fixes for [Mac](SETUP.md#mac-problems-and-fixes) or
[Windows](SETUP.md#windows-problems-and-fixes).

## 2. Tailor a CV

- [ ] Attach the CV, paste the job post and send. Note the seconds until the score appears. On the Linux
  laptop used for testing it took 40 to 60 seconds. A long job post can take a few minutes.
- [ ] While it works, note the memory in use. **Mac:** Activity Monitor, Memory. **Windows:** Task Manager,
  Performance, Memory.
- [ ] Answer the questions you can, and say "no" to the rest. Then say "go ahead".
- [ ] Approve, edit or remove the lines it suggests.
- [ ] Download the CV as Word and as PDF. If you get only one, ask for the other in the chat.
- [ ] Mac only: check that the page also works in a second browser (Safari and Chrome).

## 3. Check the files

Open the Word file in Word (on a Mac, Pages is fine too) and the PDF in your usual viewer (on a Mac,
Preview). Compare both with your original CV.

- [ ] The fonts look right.
- [ ] The sidebar and columns are in the right place. Write "none" if your CV has no sidebar.
- [ ] The page count is the same, unless you agreed to an extra page.
- [ ] Only the lines you approved have changed.

On Windows, lines in the PDF can break in slightly different places than in one made on Linux. That is
expected.

## 4. Restart

- [ ] Restart the computer and log in. Do not start GroundCV yourself.
- [ ] <http://127.0.0.1:8080> opens again. Give it a minute first.

## 5. Optional, for developers: the live tests

These use made-up data only. They need LibreOffice, Ollama and the models, and take a few hours. Run them
before you uninstall. Start in the project folder.

**Mac:**

```bash
launchctl bootout gui/$(id -u)/com.groundcv.app    # stop GroundCV
cd backend
uv sync --extra optimize --extra mcp
uv run pytest -m "not live and not needs_lo"       # fast tests
uv run pytest -m needs_lo                          # needs LibreOffice
uv run pytest -m live --live                       # a few hours
cd ..
```

**Windows:** first stop GroundCV: in Task Manager, Details, end the `pythonw.exe` tasks. If you use other
Python programs, check the command line of each task first.

```powershell
cd backend
$env:PYTHONUTF8 = "1"
uv sync --extra optimize --extra mcp
uv run pytest -m "not live and not needs_lo"       # fast tests
uv run pytest -m needs_lo                          # needs LibreOffice
uv run pytest -m live --live                       # a few hours
cd ..
```

- [ ] Note how many tests passed, failed and were skipped in each run, and the names of those that failed.

## 6. Uninstall

Save the files you want to keep first. Run this in the project folder.

**Mac:** `./uninstall.sh`

**Windows:** `powershell -ExecutionPolicy Bypass -File .\uninstall.ps1`

- [ ] It asks whether to delete your stored CV, facts and answers. "Yes" deletes the whole `.groundcv`
  folder, including saved chats and the two small models. "No" keeps it, without the log file.
- [ ] <http://127.0.0.1:8080> no longer opens, also after you log out and in again.
- [ ] Only these are left: Ollama and its two models, LibreOffice, Node.js, uv (with any Python it
  downloaded), the project folder, and `.groundcv` if you answered no. Note anything else you find.

To free the space of the Ollama models, run `ollama rm gemma4:e4b qwen3-embedding:0.6b`. You can delete the
project folder yourself.

## Notes to copy and fill in

Paste this into a [new issue](https://github.com/x-slasher/groundcv/issues). Issues are public, so read it
once more for personal text. The installer prints your system version and memory near the start.

```text
System and version:
Processor:
Memory (GB):
Seconds to the first score:
Memory in use while it worked (GB):

Write passed, failed or skipped:
1. Install:
2. Tailor a CV:
3. Word file (fonts / sidebar / page count):
   PDF (fonts / sidebar / page count):
4. Running again after a restart:
5. Developer tests (optional):
6. Uninstall:
   Left behind but not mentioned:

What was unclear:
What went wrong, and the message you saw (no personal text):
```
