# Notices

GLM-5.3-Flash-Aakaash-TFQ3. Copyright 2026 Aakaash, for this recipe’s modifications.

This recipe is derived from *GLM-5.3-Flash EXL3 on 2x DGX Spark with TensorFold's native engine*. Copyright 2026 Mia's AI Lab (MiaAI-Lab). The recipe software is licensed under the Apache License, Version 2.0. Aakaash adapted the launcher and build for four Sparks and a TFQ3 checkpoint and added TFQ3 runtime and prefill patches. Retain the authorship in the distributed patches. [License](LICENSE) · [Mia’s original notices](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/a691916c16b6287ebb79ef8ee37ea182b5240a29/NOTICE.md) · [Credits](CREDITS.md)

## TensorFold

The engine patches contain portions of TensorFold. The build fetches its pinned source, applies the patches, and includes TensorFold’s license, notice, earlier MIT notice and third-party notices in the runtime image. [TensorFold source and notices](https://github.com/ashhart/TensorFold/tree/81de26f649677aa72ae0034d4af6e010cd947038)

    TensorFold
    Copyright 2026 TensorFold contributors
    https://github.com/ashhart/TensorFold

    TensorFold is licensed under the Apache License, Version 2.0 (LICENSE) from 0.6.0.
    Releases up to 0.5.0 were MIT-licensed, and code written before 0.6.0 keeps its
    MIT notice in LICENSES/MIT.txt. Third-party code and its licenses are listed in
    THIRD_PARTY_NOTICES.md.

TensorFold’s MIT notice for code written before 0.6.0 follows.

    MIT License

    Copyright (c) 2026 TensorFold contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## GLM-5.3-Flash vision chat template

The bundled template is adapted from Z.ai’s GLM-5.3-Flash chat template. Mia’s AI Lab changed the media branch to emit GLM image and video markers. [Original checkpoint](https://huggingface.co/zai-org/GLM-5.3-Flash)

    MIT License

    Copyright (c) 2026 Z.AI Co., Ltd

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Other third-party work

The launcher and grammar-cleanup patch inherit work from Mia’s AI Lab’s four-Spark DeepSeek recipe, under Apache-2.0. The full credits identify the contributors. The inherited EXL3 support implements the format developed by Turboderp, copyright (c) 2025 Turboderp, whose ExLlamaV3 implementation is MIT-licensed. TensorFold’s RoCE implementation acknowledges the RoCEnante protocol, copyright 2026 Luke Alonso and the b12x contributors, under Apache-2.0. [Recipe credits](CREDITS.md) · [TensorFold third-party notices](https://github.com/ashhart/TensorFold/blob/81de26f649677aa72ae0034d4af6e010cd947038/THIRD_PARTY_NOTICES.md)

The NVIDIA container images, CUDA, Zig, xgrammar, DLPack, libjpeg-turbo, libwebp and optional FFmpeg build have their own license terms. The Dockerfile preserves the relevant TensorFold, grammar and codec notices in the built image. Model and drafter weights are obtained separately under their respective terms. [Dockerfile](docker/Dockerfile) · [Checkpoint and drafter credits](CREDITS.md#model-and-drafter)
