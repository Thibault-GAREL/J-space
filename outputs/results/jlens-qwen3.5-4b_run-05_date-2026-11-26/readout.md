# What the middle layers read

## Write me a short play about two friends who argue over a secret.

Last prompt token: `\n\n`. The model's own next token: `**`, `#`, `###`, `Title`, `##`

| Layer | J-lens (ours) | J-lens (Neuronpedia) | logit lens |
|---|---|---|---|
| 10 | `<|endoftext|>`, ` Shakespeare`, ` **`, ` “`, ` **“` | ` **“`, `’s`, `<|endoftext|>`, `\u`, `:` | `a`, `**`, ` trench`, `*`, `尽` |
| 11 | `<|endoftext|>`, ` Shakespeare`, ` talking`, ` \n\n`, `<|im_end|>` | `<|endoftext|>`, ` Shakespeare`, `’s`, ` Talking`, ` Theater` | `名叫`, `完成`, `adapt`, `XYZ`, `在一个` |
| 12 | `<|endoftext|>`, `...`, ` \n\n`, ` ...`, `\n\n` | `<|endoftext|>`, `...`, `…`, `<|im_end|>`, `……` | `**`, `载`, `iz`, `*`, `es` |
| 13 | `<|endoftext|>`, ` \n\n`, `<|object_ref_start|>`, ` **`, ` talking` | ` **`, ` **“`, `—a`, `�`, `’s` | `*`, `名为`, `**`, `ons`, ` fung` |
| 14 | ` **`, ` **“`, `:**`, `：**`, ` **"` | ` **“`, ` **`, `:**`, `—a`, `:` | `*`, `**`, `名为`, ` Across`, ` titled` |
| 15 | ` **`, `...**`, `  \n\n`, `...`, ` \n\n` | ` **`, ` **“`, `...**`, ` **【`, `  \n\n` | `名为`, `*`, `**`, ` titled`, `\n` |
| 16 | ` **`, ` **“`, ` **"`, ` **【`, `-**` | ` **`, ` **“`, ` **【`, `-**`, ` **-` | `名为`, `**`, `\n`, ` titled`, `名叫` |
| 17 | ` **【`, ` **`, ` **“`, `-**`, ` **"` | ` **【`, ` **`, ` **“`, `-**`, ` **[` | `**`, `-`, `�`, `###`, ` **` |
| 18 | ` **【`, ` **`, ` **“`, `-**`, `**` | ` **【`, ` **“`, ` **`, ` **«`, `-**` | `**`, `###`, `{`, `*`, `[` |
| 19 | ` **【`, ` **“`, ` **`, ` **[`, ` **"` | ` **【`, ` **“`, ` **`, ` **[`, ` **«` | ` titled`, `**`, `短`, `名为`, ` kali` |
| 20 | ` **`, `-**`, ` **【`, `**`, ` **“` | ` **`, ` **【`, ` **“`, `-**`, ` **[` | ` titled`, ` title`, `MU`, ` titles`, `title` |
| 21 | ` **`, `**`, `-**`, ` **“`, ` **【` | ` **`, `**`, ` **“`, `-**`, ` **【` | ` title`, `**`, ` titled`, ` Title`, `ねぇ` |
| 22 | ` **`, `**`, ` **【`, `-**`, ` **[` | ` **【`, ` **`, ` **[`, `-**`, `**` | ` titled`, ` title`, ` Title`, `title`, `Title` |
| 23 | ` **`, `**`, ` **“`, ` **【`, ` **[` | ` **`, ` **【`, ` **“`, `**`, ` **[` | ` title`, ` Title`, `title`, `Title`, ` titles` |
| 24 | ` **`, ` Title`, `**`, ` **[`, ` TITLE` | ` **`, ` Title`, ` **[`, `Title`, ` TITLE` | ` title`, ` Title`, `title`, `Title`, ` titles` |
| 25 | ` **`, `**`, ` **“`, ` **【`, ` **[` | ` **`, ` **【`, ` **[`, ` **“`, ` Title` | ` title`, `title`, ` Title`, `Title`, ` titles` |
| 26 | ` **`, ` **#`, ` **“`, ` **【`, ` **[` | ` **`, ` **#`, ` **“`, ` **【`, ` **[` | ` title`, `title`, ` Title`, `Title`, ` titled` |
| 27 | ` title`, ` Title`, `title`, `Title`, ` titles` | ` title`, ` Title`, `title`, `Title`, ` titles` | ` title`, `title`, ` Title`, ` titles`, `Title` |
| 28 | ` title`, ` Title`, `title`, `Title`, ` TITLE` | ` title`, ` Title`, `title`, `Title`, ` TITLE` | ` title`, ` Title`, `title`, ` titles`, `Title` |
