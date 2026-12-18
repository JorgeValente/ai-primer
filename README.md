# How modern AI (LLMs) works: a primer

*For curious readers of any background, with extra detail for programmers.*

What a Large Language Model is, how it is trained and run, what "8B vs 52B parameters" means, what hardware you
need to run one at home, how that compares with a $20 subscription, and a dated snapshot of the AI market.
It opens with a short summary of AI and why it is not intelligent.

**This page always has the latest version.** If you were given a PDF or a printed copy, check here for updates.

## Read it

| Language | Read online | PDF | Status |
|---|---|---|---|
| English | [en/llm-primer.md](en/llm-primer.md) | [en/llm-primer.pdf](en/llm-primer.pdf) | Original, kept up to date |
| Português | [pt/llm-primer.md](pt/llm-primer.md) | [pt/llm-primer.pdf](pt/llm-primer.pdf) | Translated from the English version of 18 Dec 2026; machine translation, not yet reviewed by a native speaker |
| Română / limba moldovenească (Romanian / Moldovan) | [ro/llm-primer.md](ro/llm-primer.md) | [ro/llm-primer.pdf](ro/llm-primer.pdf) | Translated from the English version of 18 Dec 2026; machine translation, not yet reviewed by a native speaker |

More languages are welcome: see [TRANSLATING.md](TRANSLATING.md).

## Corrections and feedback

Spotted an error, an outdated price or a broken link? Please [open an issue](../../issues) or contact the author
(WhatsApp: @jorginhovalente). The market snapshot (section 9) and hardware prices (section 6.2) date quickly;
each version says when it was last updated.

## Repository layout

```text
README.md            this page: what it is, languages, where the latest version is
LICENSE              CC BY 4.0
TRANSLATING.md       how to add or update a translation
en/                  English original
  llm-primer.md      the primer (source of truth)
  llm-primer.pdf     PDF made from it
pt/                  Portuguese translation (same file names)
ro/                  Romanian / Moldovan translation (same file names)
<lang>/              any further translation, same file names (e.g. es/, zh/)
scripts/
  build-pdf.sh       makes the PDF for one or all languages
  md2pdf.js          helper used by build-pdf.sh (headless Chromium)
```

## Licence

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share, translate and adapt freely, including
commercially, with credit to **Jorge Neto Valente** and a link to this repository. Copyright (c) 2026 Jorge Neto Valente.
The full licence text is in [LICENSE](LICENSE); it covers the translations too. Linked third-party material (papers,
articles, books, podcasts) is not covered and stays under its owners' terms.
