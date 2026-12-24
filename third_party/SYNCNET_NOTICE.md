# SyncNet reference and contextual crop geometry

The optional diagnostic imports SyncNet from its official repository:
https://github.com/joonson/syncnet_python

The contextual crop proportions in `src/engine/synchrony_probe.py` adapt the
upstream `run_pipeline.py` crop geometry. The evaluated upstream source commit
is `907c0b579c2e2d83f0eae1b2ac9e720cde4e5623`. Upstream source and checkpoint
files remain separate from the distributed SyncTrace repository. Preserve this
notice when redistributing the adapted geometry.

`src/encoder/syncnet_reference.py` also adapts the upstream visual/audio
architecture, retaining compatible state-dictionary names. Its dense visual
inference is an equivalent eval-mode implementation, not a new reference model.

Copyright (c) 2016-present Joon Son Chung.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
