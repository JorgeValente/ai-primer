# Translating the primer

Thank you for helping more people read it.

## Layout

Each language has its own folder named with its two-letter code (ISO 639-1), holding the same files as `en/`:

```text
pt/llm-primer.md     Portuguese
pt/llm-primer.pdf
zh/llm-primer.md     Chinese (use zh-Hans/ or zh-Hant/ if both scripts are wanted)
```

## Rules

1. **English is the source.** Translate from `en/llm-primer.md` and keep its section numbers, tables and
   anchors, so links and references stay the same in every language.
2. **Say which version you translated.** Under the title, add one line:
   `Translated from the English version of <date> by <name>.` Use the latest date in the English changelog.
3. **Keep the code blocks and the pyramid diagram as they are.** Translate only the labels inside the
   diagram if they fit in the same width; keep the alignment.
4. **Keep the credits and the licence line,** and add the translator under "Credits".
5. **Prices and names** (models, companies, products) stay in their original form; currencies stay in USD.
6. Add the footer words for your language in `scripts/md2pdf.js`, make the PDF with
   `scripts/build-pdf.sh <lang>` and commit both files. The PDF title comes from the first `# ` heading.
7. Add the language to the table in `README.md`, with its status: *complete*, *in progress* or
   *out of date (from <date>)*.

## Keeping translations current

When the English version changes, its changelog (section 12) lists what changed. Update those sections, change
the "Translated from" date, rebuild the PDF, and update the status in `README.md`.
