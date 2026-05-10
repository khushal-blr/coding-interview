# Senior AI Engineer Interview Prep

A structured, deep-dive prep series for Senior/Staff AI Engineer / Applied AI / GenAI Platform roles. Designed for Claude Code so you can resume across sessions with full continuity.

## Folder layout

```
ai-interview-prep/
├── README.md                       # this file
├── 00-master-prompt.md             # the prep style / structure / constraints
├── progress.md                     # what's covered, what's next (source of truth)
├── 01-rag-deep-dive.md             # Topic 1 — full sections 1–10
├── 01-rag-drill-questions.md       # Topic 1 — top 10 drill questions
└── ... (more topics as you go)
```

## Quickstart with Claude Code

```bash
cd ~/path/to/ai-interview-prep
claude
```

Then in Claude Code, paste this resumption prompt:

```
Read 00-master-prompt.md and progress.md.
Continue the interview prep series with the next ▶️ topic.
Follow the Section 1–10 structure and produce a separate "Top 10 Drill Questions" file.
Save new content with the next NN- prefix and update progress.md when done.
```

That's it — Claude Code will pick up exactly where this left off.

## Workflow per topic

For each topic Claude produces two files:

1. **`NN-topic-slug.md`** — Sections 1–10:
   1. Fundamentals refresher
   2. Senior-level interview questions
   3. Follow-up cross questioning
   4. Production scenarios
   5. Common failure modes
   6. Tradeoffs and design decisions
   7. Observability and evaluation
   8. FAANG/startup style questions
   9. Strong candidate signals
   10. Cheat sheet / revision notes

2. **`NN-topic-slug-drill.md`** — Top 10 high-signal questions with strong answers and senior-vs-junior signal callouts.

## How to use this material

- **Skim the cheat sheet first** (Section 10) to get the mental model.
- **Read the drill questions** as flash-card style review.
- **Practice answering out loud** — say the answer before reading the strong answer.
- **Use the Section 4 production scenarios** as mock incident drills.
- **Build your own examples** from your work (Eclipse ERP, the RAG backend you're building) — interviewers probe real experience.

## Coverage

See `progress.md` for the full topic list and current status.

## Continuing in this Claude.ai chat instead

If you ever want to keep going on Claude.ai instead of Claude Code, paste the contents of `00-master-prompt.md` and `progress.md` into a new chat, then say "continue with the next topic." Same continuity model.
