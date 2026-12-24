# Tasks: better app responses

Written 2026-12-23. Goal: replies that understand what the user meant and results that match a careful
human reading of the job post. Work from top to bottom. Background is in `docs/PROGRESS.md`; the hard rules in
`CLAUDE.md` apply to every task.

## 0. Before starting

- [ ] Read the result of the last run (Claude reports it): the second job post, then the full test set.
- [ ] Restart `groundcv serve` and try your own CV. Open the finished DOCX/PDF, not only the chat.
- [x] Commit the work so far. Nothing since 5f57728 is committed, so it exists only on this PC.
- [x] Run the live tests once (`cd backend && scripts/gate.sh 13 --live`, about 2.5 hours, browser
      closed). They have not run since the changes of 2026-12-23. `cv_student` is a known failure.
      Done 2026-12-24: 23 of 24; only that test fails (details in `docs/PROGRESS.md`).

## 1. Test set of whole conversations

Why first: real chats found faults that hundreds of passing tests missed, and rule 13 asks for numbers
before a change is adopted.

- [x] Write about 30 made-up chats: a CV, a job post, the user's messages, and what a good reply must
      and must not do. No real CV or job post text (rule 7).
- [x] Cover messy replies: "they are too basic to list", "both", a place with no skill name, a reply to
      an older question, a yes and a no in one message, typos, a question instead of an answer.
- [x] Cover different jobs: tech and non-tech, duty-heavy, pasted without bullets, "at least one of".
- [x] Check in code what can be checked: what was recorded, score, lines added, nothing invented,
      nothing approved that was dropped.
- [x] Keep some chats aside and never tune on them.
- [x] Run it with the real model and save the numbers as the "before".

Done when: one command prints a pass rate, and the "before" is in `docs/PROGRESS.md`.

## 2. Show the model the question it is reading an answer to

Why: the answer reader gets the reply and the list of skills, not the question just asked. This is the
root of "isn't on this job's list". The current fix covers common English phrases only.

- [x] Add the open question to the `parse_answers` input (`backend/core/prompts/parse_answers.md`,
      `parse_answers` in `backend/core/gaps.py`). Variable parts go last.
- [x] Let the model answer "unclear", so the app asks again. A hint is never a yes (rule 1).
- [x] Record the model replies again (`backend/scripts/rerecord.py`).
- [x] Compare before and after on task 1 and the existing answer evals. Keep it only if it is better.
- [ ] (not done, see PROGRESS) Then remove the phrase rules in `backend/core/questions.py` that are no longer needed.

Done when: the pass rate goes up and no existing eval goes down.

## 3. Understand the job, not only its keywords

- [x] **Decide (owner):** should the main work in the duties be listed and asked about? Example: a post
      whose work is writing automated checks. Today duties that name no tool are ignored. This
      affects every job post.
- [x] Group requirements by meaning. Today only debugging, refactoring and optimization have a word list
      (`_ABILITIES` in `backend/core/jd_lines.py`).
- [x] Compare the score with a human verdict on at least 10 varied posts.

Done when: label agreement is not lower than the baseline (tech 0.941, non-tech 0.957) and the
human comparison is written down.

## 4. Replies that sound less scripted

- [x] Let the model word the reply from facts that code picked. Code still decides the score and the facts.
- [x] Check every reply against those facts; use today's fixed sentence when the check fails.
- [x] Measure the extra seconds per reply, and decide whether it is worth it.

Done when: task 1 shows no invented claim and you prefer the new replies in a side-by-side reading.

## 5. A stronger model

- [ ] Check which larger local models fit. This PC has about 15 GB of memory, about 3 GB free in the last runs.
- [ ] Compare them with `backend/scripts/bench_models.py` and task 1: quality, seconds, memory.
- [ ] No cloud model: it would break rule 5 (everything stays on this machine).

Done when: the numbers show whether a change of default model is worth the time and memory.

## Smaller open items

- [x] Review the 58 draft labels in `backend/tests/eval/described/labels/` and set `draft: false`.
- [x] Decide on the two `cv_student` rows (0.931 against 1.0). Decided 2026-12-24: the labels are right
      (partial), the model is a little generous, and 0.931 is the accepted baseline.
- [x] First answer takes over a minute, and over 4 minutes for a long post: find where the time goes.
      Found 2026-12-24 from saved timings (short test CV and post): checking and reading the post is 40 of
      the 60 s analysis; reading the CV is another 51 s. About two thirds of model time is writing the
      reply, not reading the prompt. To try with the model: let `extract_cv` and `extract_jd` leave out
      empty fields. Measured 2026-12-24: CV reading 26% faster, long posts checked by an outline; see
      "Measured with the model" in `docs/PROGRESS.md`, Stage 14.
- [x] "Backend Developer, Berlin" can still make the letter take Berlin for the company.
- [ ] The remaining human checks in `docs/PROGRESS.md`.
