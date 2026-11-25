# What the middle layers read

## Write me a short play about two friends who argue over a secret.

Last prompt token: `q`. The model's own next token: `e`, `x`, `h`, `v`, `g`

| Layer | J-lens (ours) | logit lens |
|---|---|---|
| 10 | `e`, `x`, `h`, `v`, `g` | `x`, `e`, `v`, `h`, `w` |
| 11 | `e`, `x`, `h`, `v`, `g` | `x`, `e`, `v`, `h`, `b` |
| 12 | `e`, `x`, `h`, `v`, `g` | `x`, `e`, `v`, `h`, `b` |
| 13 | `e`, `x`, `h`, `v`, `g` | `x`, `e`, `v`, `h`, `b` |
| 14 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `b` |
| 15 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `b` |
| 16 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `b` |
| 17 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `v`, `h`, `b` |
| 18 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `b` |
| 19 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `}` |
| 20 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `}` |
| 21 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `w` |
| 22 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `b` |
| 23 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `b` |
| 24 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `v`, `h`, `b` |
| 25 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `v`, `b` |
| 26 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `h`, `g`, `b` |
| 27 | `e`, `x`, `h`, `v`, `g` | `e`, `h`, `x`, `g`, `b` |
| 28 | `e`, `x`, `h`, `v`, `g` | `e`, `x`, `g`, `h`, `}` |
