---
name: normalizer
description: "Changing how Kokoro-FastAPI reads text aloud, or adding a language: the Normalizer contract, registry, readings report, and test expectations. Use when adding, changing or reviewing text normalization under api/src/services/text_processing/normalization/."
---

Read [AGENTS.md](../../../AGENTS.md) and [CONTRIBUTING.md](../../../CONTRIBUTING.md) first. They contain the house rules.

# Text normalizers

A normalizer spells out numbers, money, times, URLs, etc. as words. It runs before the phonemizer (espeak), which turns words into sounds. Each language has its own normalizer. English and Brazilian Portuguese have one. Text in other languages goes to the phonemizer without these changes.

## Where things live

All of these files are in `api/src/services/text_processing/normalization/`:

- `base.py`: `Normalizer`, the base class. A normalizer is a series of passes, and each pass rewrites one kind of text. `pass_order()` sets the order and `normalize()` runs the passes. The passes that fit every language (quotes, CJK punctuation, whitespace) are already written. Every other pass returns its input unchanged until you override it. If a language needs a different order, override `pass_order()`.
- `english.py`: `EnglishNormalizer`, the most complete example.
- `english_data.py`: the English tables for TLDs, units, symbols and currencies.
- `portuguese.py`: `PortugueseNormalizer`, a smaller example (numbers, currency, times, units). Start from this one for a new language.
- `__init__.py`: `LANGUAGES`, the list of active normalizers. Each class sets its language codes in `lang_codes`.

## Changing a reading

1. In the test file for that language, add a `CASES` row for the fix. Add a second row for a similar input that must stay the same.
2. For English, commit the change and run the [report](../../../scripts/normalizer_report/README.md). It reads a fixed set of example lines before and after your change, and lists the lines that differ. It compares commits, so it does not see uncommitted code.
3. Read every line in the list. The report shows what changed, not whether the new reading is right.
4. If your fix is not in the list, the report has no example of it. Add a line with that kind of text to `scripts/normalizer_report/inputs/modern.txt` and run the report again.

A PR that changes normalization code gets the same report. It is on the summary page of the "Normalizer Report" check.

## Adding a language

1. Create `normalization/<language>.py` with a subclass of `Normalizer`.
2. Set `lang_codes` to the Kokoro pipeline codes for the language (`p` for Portuguese, `e` for Spanish, etc.).
3. Override the passes that you need. Start with `numbers`, which also spells out money. espeak already reads plain digits, so currency, times and units matter most. The `num2words` package is already installed and spells out whole numbers in most languages.
4. Add an instance of the class to `LANGUAGES` in `__init__.py`.
5. Add `api/tests/test_normalizer_<language>.py` with a `CASES` table of `(input, expected, options)` rows. Use `test_normalizer_portuguese.py` as the model.

`test_normalizer_contract.py` automatically tests every language in `LANGUAGES`. It makes sure that a normalizer never raises an error, and that a second run does not change the text again.

## Gotchas

### Patterns

- Passes run in order: `units` (only with `unit_normalization`), then `times`, then `numbers`. Text that an early pass rewrites is hidden from the later ones.
- A pattern that matches digits must also match the minus sign, or `-2 km` keeps a bare `-`. It must also reject a letter, digit or colon just before the number (`(?<![\w:])`), or `abc2km` and `12:30min` are read as units.
- Reject malformed input as a whole, for example with `(?!\d|[.,]\d)` at the end of the pattern. The `numbers` pass then reads it as plain numbers. Half a match reads worse than no match.
- Put a limit on every digit repeat (`\d{1,30}`, `(?:\.\d{3}){1,9}`). This keeps the regex fast on long input, and leaves very long numbers to the phonemizer.

### Text

- Upper and lower case change the meaning of a unit: `mA` is milliamps and `MA` is megaamps. Look the unit up with `casefold()`, then use the original text to choose the prefix.
- Some characters have two forms that look alike. Cover the micro sign (U+00B5) and the Greek mu (U+03BC), and cover both `-` and `–` in ranges.
- Decide how to read a number format from another language (`$1.50` in Portuguese text), and add a test for it.

### num2words

- It raises `OverflowError` on large values (from 10^18 in `pt_BR`, and the limit is different for each language). Catch the error in every pass that calls it, and return the digits unchanged.
- Give it an int, not a Decimal. It converts a Decimal to a float, which loses precision, and loses the sign between -1 and 0. Spell the decimal part digit by digit and add the word for the sign yourself.
- It does not know grammatical gender. Fix the gender in its output (`duas horas`, `duzentas libras`).
- It adds its own punctuation to large numbers (`dois milhões, duzentos`). Remove the punctuation before you match words in its output.

## Testing

- The time that a regex takes must grow in line with the length of the text, not faster. `test_normalizer_redos.py` has long repeated inputs that caused slow patterns in the past. Add one there for each new pattern, with the option that turns on its pass.
- The contract tests use the default options, so they do not cover `units`. Only the rows in the test file for the language cover that pass.
- For each pattern, add rows for a negative number, a huge number, and a similar input that must stay the same (a clock time, an identifier).
- Before you stage, run the tests and the linter:

```bash
uv run pytest api/tests/test_normalizer*.py
uv run --only-group lint ruff format .
uv run --only-group lint ruff check . --fix
```
