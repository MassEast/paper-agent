# Paper Agent

![Paper Agent screenshot](docs/screenshot.png)

A free, open-source, self-hosted **literature review assistant** ("Paper Agent"). It tracks multiple research projects at once — each with its own research interest, keywords, and nightly crawl schedule — crawling arXiv and Semantic Scholar (and bioRxiv, if you switch it on), screening candidates with an LLM, and surfacing **everything you need to judge a paper in seconds**: a brief AI summary, figure 1, a direct PDF link, citation count, author affiliations, and a chat that has read the whole paper for whatever the summary doesn't answer. New papers land in an always-up-to-date database and get emailed to you, so keeping up with your field stays fun instead of overwhelming — even with how much gets published these days.

All it needs to run is any LLM that speaks the standard chat-completions API — that can be a small locally-hosted model just as well as a large one; I've only tested it at the scale described below, but nothing about the tool requires it in general.

Despite the name, there is not really an agent loop. Crawling, deduplication, scheduling and emails are plain code; the LLM gets one well-defined question at a time (does this paper fit, summarize it, what are its contributions, which links are its code), and nothing it answers decides what the program does next.

## Why this exists

I built this initially only for myself to solve a pressing real problem: staying on top of a fast-moving subfield without spending an hour a day on arXiv, without getting too biased by LinkedIn hype trains, and — just as often — to onboard fast onto a new topic when I only had one or two papers as leads.

Personally, I'd gotten curious about LLM anatomy after reading dnhkng's [Rys post](https://dnhkng.github.io/posts/rys/). A few weeks of automated crawling later, my instance of this tool surfaced [arXiv:2606.06574](https://arxiv.org/abs/2606.06574) — a paper I probably wouldn't have found by manually searching, given how little visibility it had (few stars on its GitHub repo, for example). That paper turned into a real research thread, which led to a paper I co-wrote, [RE-PoLar](https://datexis.github.io/RE-PoLar/).

## My setup

I've been running this in production at Berliner Hochschule für Technik (BHT) (thanks, [RIS](https://labor.bht-berlin.de/ris)!) against a real self-hosted LLM since ~mid-2026, handling multiple concurrent research projects with nightly automated crawls. Concretely, here's what I actually run:

- **Model**: a quantized [MiniMax M2.7](https://huggingface.co/cyankiwi/MiniMax-M2.7-AWQ-4bit) deployment, self-hosted on one DGX node (8× A100, 40GB each) via vLLM.
- **App deployment**: Kubernetes (single-replica Deployment + CronJob sharing one SQLite database on a PVC), Docker image built from the included `Dockerfile`.
- **Energy**: the nightly crawls of 12 projects (about 3–4M tokens) add roughly 0.6–0.7 kWh to the LLM node's power draw, measured once against its idle draw in December 2026: about 0.2 Wh per 1,000 tokens, or around €0.20 a night at €0.30/kWh (upper bound, node only, no cooling).

None of that is required to run this tool — see [Quick start](#quick-start) below for pointing it at any endpoint that speaks the same standard API (a self-hosted vLLM/Ollama/llama.cpp server, or a completely different setup entirely).

## How it works

```mermaid
flowchart TD
    subgraph Phase1["1. Find candidates"]
        direction LR
        RI["Research interest<br/>(free text — or LLM-drafted from<br/>papers already in Collection)"] -->|"LLM: extract keywords<br/>(or enter manually)"| KW["Keywords<br/>(saved & reused across crawls)"]
        SCHED["Crawl trigger<br/>(manual date range, or<br/>nightly auto)"] --> ARX["arXiv search"]
        KW --> ARX
        KW --> BIO["bioRxiv<br/>(if switched on)"]
        ARX --> CAND["Candidate papers"]
        BIO --> CAND
        SS["Semantic Scholar<br/>recommendations<br/>(arXiv, bioRxiv, journals)"] --> CAND
        CITE["New papers citing<br/>Collection<br/>(Semantic Scholar:<br/>arXiv, bioRxiv, journals)"] --> CAND
    end

    subgraph Phase2["2. Screen & enrich"]
        direction LR
        Q{Relevant?} -- yes --> DEEP["LLM: deep relevance check<br/>(full text: HTML, else PDF)<br/>+ why it's relevant"]
        Q -- no --> DROP["Discarded"]
        DEEP -- no --> DROP
        DEEP -- yes --> FIG["Figure, citation count<br/>+ institutions<br/>(arXiv / bioRxiv /<br/>Semantic Scholar)"]
        FIG --> SUM["LLM: neutral summary +<br/>main contributions"]
    end

    subgraph Phase3["3. Store & notify"]
        direction LR
        DB[("SQLite database")] --> NEW["New Papers (inbox)"]
        NEW -->|"user tags"| COLL["Collection<br/>(Important / To Read / Discuss)"]
        COLL --> TRASH["Trash"]
        NEW --> TRASH
        NEW -->|"Re-screen<br/>(after interest change)"| TRASH
        NEW -->|"Nightly full-text re-read<br/>(screened from abstract only)"| TRASH
        DB -->|"LLM: pick featured paper"| MAIL["Notification email"]
    end

    CAND -->|"LLM: quick relevance check<br/>(vs. research interest +<br/>Collection excerpts)"| Q
    SUM --> DB
    COLL -.->|"seeds<br/>(up to 100)"| SS
    COLL -.->|"seeds (50 per crawl,<br/>in turn)"| CITE

    classDef external fill:#2563eb,color:#fff,stroke:#1e40af,stroke-width:1px
    classDef llm fill:#7c3aed,color:#fff,stroke:#5b21b6,stroke-width:1px
    classDef store fill:#334155,color:#fff,stroke:#1e293b,stroke-width:1px
    classDef endpoint fill:#16a34a,color:#fff,stroke:#15803d,stroke-width:1px
    classDef dropped fill:#64748b,color:#e2e8f0,stroke:#334155,stroke-width:1px,stroke-dasharray:3 3
    class ARX,BIO,SS,CITE external
    class Q,DEEP,SUM llm
    class DB store
    class RI,NEW,COLL,MAIL endpoint
    class DROP,TRASH dropped
```

The dashed edges are a feedback loop: papers you've already curated into Collection seed Semantic Scholar's recommendations, and they are also checked for new papers that cite them (up to 50 per crawl, the ones checked longest ago first, so a larger collection is covered in turn over a few nights). The recommendations are asked for in groups of 10 seed papers (up to 100, best-tagged first): Semantic Scholar returns at most 500 per request, ranked by similarity over the last few months rather than by date, so a single request has only a few papers from the last days among them; each smaller group gets its own 500, and together they reach many more recent papers. A Collection paper that is not on arXiv seeds both by its DOI (or, without one, a Semantic Scholar title match), and both sources keep bioRxiv preprints and journal papers, not only arXiv ones: with biology or chemistry papers in the Collection most of what they find is published in journals. A journal paper is judged on its abstract unless its PDF is openly available from a site on the open-access list. A citing paper isn't necessarily relevant (widely cited papers are cited by work from every corner of the field), so these candidates go through the same screening as the rest. Collection papers also quietly inform two LLM steps not drawn above — keyword extraction and relevance screening both get calibration excerpts from your Collection too — so **the tool gets better targeted the more you curate**.

**Paper cards.** Each paper card shows a neutral AI summary (shared by every project the paper is in) and, per project, a short **"Why it's relevant"** line that the deep relevance check writes against that project's research interest. A paper that fits a different project can be **copied or moved** into that project's Collection from its card. After you change the research interest, **Re-screen** in New Papers re-checks the papers still waiting there and moves the ones that no longer fit to Trash, where you can restore them. Papers someone added by hand, put back (restored or moved back to New Papers), voted on, wrote notes on or asked the chat about are never moved.

**Summary source.** Next to "AI Summary" each card says what the summary was made from: the paper's full text, or **"⚠ from abstract only"** when no full text could be fetched (hover for why). Regenerate tries the full text again.

**Ask about a paper.** Every card has an "Ask about this paper" chat. The model reads the paper's full text (arXiv's or bioRxiv's HTML version, else the PDF; the chat says "⚠ Abstract only" when neither is available) together with the project's research interest, and answers in markdown with rendered math. The chat is saved with the paper, per project like the notes, and visible to everyone on the project; Copy / Move takes it along. Answers stream in as they are written (the model's thinking is never shown, stored, or sent back), keep going if you close the page, and can be stopped. Questions sent while an answer is coming are queued. The header shows how much of the model's context window the conversation fills; when it is full you clear the chat rather than have old turns silently dropped. Each question re-sends the paper, but the LLM server's prefix cache usually makes follow-up questions start answering within a second.

**Where a paper came from.** Each card also says how the paper got into the project: found by a crawl, added by hand, or copied / moved from another project. For a crawl find it says which way, and lists all of them when there were several: the keyword it matched, a Semantic Scholar recommendation, or the Collection paper it cites (e.g. *Found via keyword "sparse attention" · cites "Attention Is All You Need" (+2)*). arXiv is searched with all keywords at once, so the keyword is looked up in the title and abstract afterwards; when arXiv matched a word variant that isn't there literally, the card just says "arXiv keyword search". Hovering the line spells it out, one sentence per way (e.g. *It cites "Attention Is All You Need" from Collection.*).

**Reading through papers.** Each tab (New Papers, Collection, Trash) shows one card at a time: step through them with the ‹ / › buttons, the arrow keys or a swipe on a phone, or click a title in the list on the left. Collecting or trashing a paper brings up the next one in its place. The search box above the list ignores accents ("stefani" finds "Štefánik"), and you can just start typing on the page to search.

**New versions.** When arXiv has a newer version of a paper, its card says so, with the authors' comment. For a Collection paper the nightly run rewrites the summary from the new version and adds "What changed from v1 to v2" (the old summary is kept), and the title list marks it "● New version" until you click Seen.

**Peer-reviewed or preprint.** A switch above the paper list shows All, Peer-reviewed or Preprints (with how many each tab has), and every paper in the list carries its venue ("ICLR 2026", "Workshop · …") or "Preprint". The venue comes from the paper itself (its first page or the authors' arXiv comment, read by the LLM and kept only if the text names it), else the journal reference the authors gave on arXiv, else Semantic Scholar's venue or journal. Workshops count as peer-reviewed but keep their own badge. "Preprint" only means none of these named a venue: arXiv's data is checked weekly (and the paper read again when a new version comes out) and Semantic Scholar's monthly, so a recently accepted paper can still show as a preprint for a few weeks. On 2026-12-08, about half of the arXiv papers released more than six months earlier had a venue; where the paper and Semantic Scholar both named one, they agreed every time (52 papers). The card's Venue line says where its venue came from.

**Which keyword brings in what.** All keywords go into one search, so afterwards each paper is checked for which keywords it matched (with the same word-form matching as the search). In Find papers, each keyword shows how many papers it matched in the last crawl and how many papers it brought into the project, with how many of them are in Collection. A keyword that matches more than 50 papers a day (`KEYWORD_WARN_PER_DAY`) gets a warning there, in the count step and in the crawl email: each of those papers gets screened, so a broad keyword ("generator") costs a lot and a more specific phrase usually does better.

**Crawl email.** The crawl email lists each source with how many papers it found and how many of those were added (e.g. *Papers citing the Collection: 60 (5 added)*), so over a few nights you can see which source brings the relevant papers. A paper found several ways counts in each of its rows, so the rows add up to more than the total, but it is screened only once. Each address picks Nightly, Weekly or Off in Settings. Weekly means one email on Monday with the week's numbers, three picks of the week and more papers still waiting in New Papers. New addresses start on weekly.

**No duplicates.** A paper that is already in the project (New Papers, Collection or Trash) is never added again. Papers the screening rejected are remembered too and skipped without another LLM call, as long as the research interest and Collection stay the same; change either and earlier rejects get checked again.

**Adding papers.** You can also add any paper directly by pasting its URL. A bioRxiv link becomes the same paper a bioRxiv crawl would store (full text, figure 1, institution, citations). It first tries to resolve the paper to its arXiv version — an explicit arXiv link on the page, a DOI match, or (as a last resort) a title search in the local arXiv copy — and if found, treats it as a regular arXiv paper with full enrichment. If no arXiv version exists, the landing page's title/abstract/authors are still read regardless of domain, but the actual PDF (used for page count and author-institution extraction) is only downloaded from a small allowlist of open-access hosts — arXiv, ACL Anthology, PMLR, OpenReview, NeurIPS Proceedings, CVF (CVPR/ICCV/ECCV), AAAI, IJCAI, JMLR, bioRxiv — out of respect for publisher licensing terms. For anything else, you still get the metadata, just not a downloaded PDF. Publishers that block automated requests (ScienceDirect, Cell, Wiley and others) still work: title, abstract and authors then come from the open metadata services OpenAlex and Crossref, found by the DOI in the link (for Elsevier links, by the article id).

While a paper is being added, its card fills in as you watch: it shows what is being fetched ("Fetching the figure", "Writing the AI summary…") and redraws itself as the details arrive, no reload needed.

Every LLM step is a plain prompt template in [`app/prompts.py`](app/prompts.py). For example, the relevance check that filters candidate papers:

```
Evaluate if this paper is relevant for the research project.

Research interest:
{research_interest}

{ref_text}

Candidate paper:
Title: {title}
Abstract: {abstract}

Return JSON only: {"relevant": true} or {"relevant": false}
```

`{ref_text}` is up to `REFERENCE_PAPERS_LIMIT` papers (default 15, configurable) from your "Collection" for that project — each as its title plus the first 400 characters of its abstract — included so the LLM has concrete calibration examples of what "relevant" means to you beyond the free-text description. Selected by tag priority (`important` → `to_discuss` → `to_read` → untagged), then filled with an even mix of your newest and oldest additions once a tier runs out of room. The same selection feeds keyword extraction and research-interest generation/refinement too. Direct links to all prompt templates, mapped to the diagram above:

| Diagram step                                                   | Prompt                                                                                                 |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| Research interest from Collection / refine existing text      | [`RESEARCH_INTEREST_FROM_COLLECTION`](app/prompts.py#L116-L131) / [`RESEARCH_INTEREST_IMPROVE`](app/prompts.py#L218-L235) |
| Extract keywords                                               | [`KEYWORD_EXTRACTION`](app/prompts.py#L6-L18)                                                          |
| Quick relevance check                                          | [`RELEVANCE_QUICK`](app/prompts.py#L20-L36)                                                            |
| Deep relevance check + why it's relevant                       | [`RELEVANCE_DEEP`](app/prompts.py#L38-L62)                                                             |
| Summary + main contributions                                   | [`SUMMARY_WITH_FULL_CONTENT`](app/prompts.py#L67-L83) / [`MAIN_CONTRIBUTIONS`](app/prompts.py#L103-L114) |
| Why it's relevant, for copied/moved papers + the one-off refill | [`RELEVANCE_REASON`](app/prompts.py#L85-L101)                                                        |
| Institutions (LLM fallback, batched after all papers screened) | [`INSTITUTION_EXTRACTION`](app/prompts.py#L207-L216)                                                   |
| Code, project page, corresponding authors, venue              | [`PAPER_RESOURCES`](app/prompts.py#L161-L205)                                                              |
| Pick featured paper                                            | [`FEATURED_PAPER_SELECTION`](app/prompts.py#L133-L145)                                                 |
| Picks of the week (weekly email)                               | [`WEEKLY_PICKS`](app/prompts.py#L147-L159)                                                                 |
| Ask about a paper (chat on a card)                             | [`PAPER_CHAT_SYSTEM`](app/prompts.py#L239-L257)                                                        |
| What changed in a new arXiv version (Update summary)           | [`VERSION_CHANGES`](app/prompts.py#L277-L292)                                                    |

## Quick start

```bash
git clone <this-repo>
cd paper-agent

python3.11 -m venv .venv   # must be 3.11
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env: set LLM_API_BASE / LLM_API_KEY / LLM_MODELS to point at any
# endpoint that speaks the standard chat-completions API (a self-hosted
# vLLM/Ollama/llama.cpp server, or a gateway in front of one), plus
# SECRET_KEY and SITE_PASSWORD

LOG_LLM=1 .venv/bin/python -m flask run --port 5001
```

Open `http://localhost:5001`, log in with `SITE_PASSWORD`, create a project, describe your research interest, then click "Find papers", check the keywords and start the first crawl.

## Configuration

All configuration is via environment variables — see [`.env.example`](.env.example) for the full list with explanations. The ones that matter most:

| Variable                           | Required | What it does                                                                               |
| ---------------------------------- | -------- | ------------------------------------------------------------------------------------------ |
| `LLM_API_BASE`                     | yes      | Base URL of a standard chat-completions endpoint (vLLM, Ollama, etc.)                      |
| `LLM_API_KEY`                      | yes      | API key for that endpoint                                                                  |
| `LLM_MODELS`                       | yes      | Comma-separated model names, tried in order as a fallback cascade                          |
| `SECRET_KEY`                       | yes      | Flask session secret                                                                       |
| `SITE_PASSWORD`                    | yes      | Single shared password for the whole site                                                  |
| `SCHOLAR_API_KEY`                  | no       | Semantic Scholar API key — without it, Scholar calls are unauthenticated (rate-limit risk) |
| `RESEND_API_KEY` / `NOTIFIER_TYPE` | no       | Email notifications — see `.env.example` for the SMTP fallback option                      |
| `LLM_MAX_CONCURRENCY`              | no       | At most this many LLM requests at once from one process, for an endpoint with a concurrency quota (unset = no limit) |
| `LLM_MAX_CONCURRENCY_DURING_NIGHTLY` | no     | The web app's limit while the nightly job runs, so both together stay within the quota (unset = no change) |
| `CHAT_CONTEXT_TOKENS`              | no       | Context window of the first model in `LLM_MODELS`, for the paper chat's usage meter (default 196000) |
| `SERVER_URL`                       | no       | Public URL of your instance, used for links in emails (default: localhost) |
| `ADMIN_EMAIL`                      | no       | Nightly job only: gets an alert when arXiv's feed is 2+ weekdays behind |

## Deployment

Docker image + Kubernetes manifests are included. The web server (gunicorn, single worker process — see `AGENTS.md` for why) and the nightly crawl (CronJob) share one SQLite database on a PVC.

```bash
docker build -t <your-registry>/<your-image>:latest .
docker push <your-registry>/<your-image>:latest
```

Copy the example manifests and fill in your own registry, ingress host, and secrets:

```bash
cp k8s/deployment.yaml.example k8s/deployment.yaml
cp k8s/cronjob.yaml.example k8s/cronjob.yaml
cp k8s/ingress.yaml.example k8s/ingress.yaml
cp k8s/secret.yaml.example k8s/secret.yaml
cp k8s/backup-cronjob.yaml.example k8s/backup-cronjob.yaml
```

Then:

```bash
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/backup-pvc.yaml
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/ingress.yaml
kubectl apply -f k8s/cronjob.yaml
kubectl apply -f k8s/backup-cronjob.yaml
```

### Local arXiv copy

The arXiv keyword search reads a local copy of arXiv's metadata (a separate SQLite file next to the database), which the nightly run refreshes over arXiv's OAI-PMH feed before it crawls. Fill it once with `scripts/arxiv_harvest.py --since <date>` (or `--full` for all of arXiv, about 8 hours). Dates before the copy starts fall back to arXiv's search API. I switched to it because arXiv's search API is a poor fit for nightly crawls: it returns at most 200 results per query and answered about one in four of my nightly searches with "too many requests". For bulk metadata, arXiv itself points to OAI-PMH. A project's search now takes about two seconds.

### Backups

`related-work-db-backup` is a separate daily CronJob (`k8s/backup-cronjob.yaml.example`, `scripts/backup_db.py`) that snapshots the live database onto its own PVC (`k8s/backup-pvc.yaml`). It uses SQLite's own [online backup API](https://www.sqlite.org/backup.html) rather than a plain file copy, which matters because the app runs in WAL mode (`PRAGMA journal_mode=WAL`): a raw `cp` of the `.db` file can miss recently-committed data that's still sitting in the `-wal` file, or catch the file mid-checkpoint. Each snapshot is verified (`PRAGMA integrity_check` + a row count) immediately after it's written, and old snapshots are pruned once they exceed `BACKUP_RETENTION_DAYS` (default 30).

Schema migrations run automatically on startup (plain `ALTER TABLE` statements, no Alembic — see `AGENTS.md`). To redeploy after a code change:

```bash
docker build -t <your-registry>/<your-image>:latest .
docker push <your-registry>/<your-image>:latest
kubectl rollout restart deployment/related-work
```

The CronJob always pulls `:latest` at job start, so it needs no separate restart. To test the nightly crawl without waiting for its schedule, run `scripts/nightly_crawl.py` directly with `CRAWL_HOUR_OVERRIDE=all` set (bypasses the per-project hour filter).

## Planned

- **Spend fewer tokens on screening.** The pipeline was built for recall, not cost: every candidate gets an LLM relevance check. A cheap first pass (embedding similarity to Collection, or a reranker) could drop the clear misses before the LLM sees them. To build it, first replay past crawls to measure how many papers that were accepted the pre-filter would have cut, and only use it if that number is close to zero.
- **Negative examples for the recommendations.** Semantic Scholar's recommendation endpoint also accepts papers you *don't* want more of. The papers in Trash could go there, to steer recommendations away from what was rejected. Not done yet because Trash also holds papers that fit the topic but weren't interesting enough, so the effect is unclear; it would need a before/after comparison of what the recommendations bring in.

- **Merge duplicate papers.** The same work can end up twice in a project, for example a bioRxiv preprint and its later journal version (two DOIs), or a paper pasted by hand and also found by a crawl. A "merge" action on a card would keep one paper with both papers' tags, notes and chat.

## Contributing

See [`AGENTS.md`](AGENTS.md) for repo conventions, dev commands, and an architecture deep-dive — written for both human and AI-agent contributors.

## License

[MIT](LICENSE)
