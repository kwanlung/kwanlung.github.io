const CJK_CHARS = new RegExp("[\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff]", "g");
const LATIN_WORDS = /[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*/g;
const FENCED_CODE = /(```|~~~)[\s\S]*?\1/g;

const CJK_CHARS_PER_MINUTE = 300;
const WORDS_PER_MINUTE = 200;

/**
 * Estimates reading time in minutes from raw markdown body.
 * CJK characters and Latin words are counted at separate rates because
 * a Chinese character carries roughly a word's worth of meaning.
 * Fenced code blocks are excluded: they are scanned, not read prose-style.
 */
export function getReadingTime(body: string): number {
  const text = body.replace(FENCED_CODE, " ");
  const cjkCount = (text.match(CJK_CHARS) ?? []).length;
  const wordCount = (text.replace(CJK_CHARS, " ").match(LATIN_WORDS) ?? [])
    .length;
  return Math.max(
    1,
    Math.ceil(
      cjkCount / CJK_CHARS_PER_MINUTE + wordCount / WORDS_PER_MINUTE
    )
  );
}