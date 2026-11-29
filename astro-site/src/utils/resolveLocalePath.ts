import type { CollectionEntry } from "astro:content";
import { getRelativeLocaleUrl } from "astro:i18n";
import { getPostSlug, getPostUrl } from "./getPostPaths";
import { slugifyAll } from "./slugify";

const safeDecode = (value: string) => {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
};

/**
 * Resolves the equivalent of a locale-stripped path in `toLocale`.
 * `path` is root-relative without locale prefix or trailing slash
 * (e.g. "/", "/posts/slug", "/tags/java", "/about").
 *
 * Returns undefined when no equivalent content exists in the target
 * locale: unpaired posts, tags used only in the source locale, and
 * paginated listings (page numbers are not comparable across locales).
 */
export function resolveLocalePath(
  posts: CollectionEntry<"posts">[],
  path: string,
  fromLocale: string,
  toLocale: string
): string | undefined {
  const toUrl = (p: string) =>
    getRelativeLocaleUrl(toLocale, p === "/" ? "" : p.slice(1));

  if (fromLocale === toLocale) return toUrl(path);

  if (/^\/posts\/\d+$/.test(path)) return undefined;

  if (path.startsWith("/posts/")) {
    const slug = path.slice("/posts".length);
    const current = posts.find(
      p => p.data.lang === fromLocale && getPostSlug(p.id, p.filePath) === slug
    );
    if (!current?.data.translationKey) return undefined;
    const translation = posts.find(
      p =>
        p.data.lang === toLocale &&
        p.data.translationKey === current.data.translationKey
    );
    return translation
      ? getPostUrl(translation.id, translation.filePath, toLocale)
      : undefined;
  }

  if (path.startsWith("/tags/")) {
    const tag = safeDecode(path.slice("/tags/".length).split("/")[0]);
    const tagExists = posts.some(
      p => p.data.lang === toLocale && slugifyAll(p.data.tags).includes(tag)
    );
    return tagExists ? toUrl(`/tags/${tag}`) : undefined;
  }

  return toUrl(path);
}