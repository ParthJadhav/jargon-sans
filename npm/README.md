# Jargon Sans

A variable font that recognizes 1,349 technical terms in English. Try “add a little message in the corner that goes away” to see “add a toast”.

[Playground](https://www.parthjadhav.com/jargon-sans) · [Source and limitations](https://github.com/ParthJadhav/jargon-sans)

Install with `npm install https://github.com/ParthJadhav/jargon-sans/releases/download/v0.1.0/jargon-sans-0.1.0.tgz`. In a project with CSS imports, add `import "jargon-sans/index.css"` and use the class on a text field or paragraph.

```html
<textarea class="jargon-sans">make the search wait until i stop typing</textarea>
```

```css
.jargon-sans.notes { font-feature-settings: "ss13"; line-height: 1.75; }
.jargon-sans.fewer { font-feature-settings: "ss15"; }
.jargon-sans.more { font-feature-settings: "ss14"; }
.jargon-sans.same-ink { font-feature-settings: "ss12"; }
```

The font runs locally. It changes the display only. Copying or submitting the field sends the original words. Use the playground to review and copy the substitutions. Suggestions can be wrong. Keep original text available for accessibility.

Based on Geist by The Geist Project Authors. Distributed under the SIL Open Font License 1.1. See OFL.txt.
