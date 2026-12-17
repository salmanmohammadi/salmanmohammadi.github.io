---
layout: index_layout
title: salman mohammadi
---

<p>
  I'm&nbsp;<a href="https://www.linkedin.com/in/salman-m-a541a6152/">Salman Mohammadi</a>.
</p>

<p style="display: block;">
  I'm a research scientist / engineer at
  <a href="https://lumalabs.ai/">Luma AI</a>,
  working on scaling multimodal reinforcement learning and
  training infrastructure. My work spans distributed training,
  inference, and simulation across robotics, diffusion models,
  and VLMs.
</p>

<p style="display: block;">
  Previously, I worked at
  <a href="https://axolotl.ai/">Axolotl AI</a>
  on open-source LLM training and fine-tuning. I was also a
  core maintainer of
  <a href="https://github.com/pytorch/torchtune">PyTorch torchtune</a>,
  focusing on reinforcement learning and post-training methods.
</p>

<p style="display: block;">
  Before that, I worked on machine learning research for
  medical imaging at Canon Medical Research Europe.
</p>

<!-- {: class="centered-text"} -->

<!-- {: class="centered-text"} -->

Artificial intelligence could be the most transformative technology ever created. I'd like to make sure it has a positive impact on humanity. See some of my writing below:

<!-- {: class="centered-text"} -->

{%- assign posts = site.content | where_exp: 'post', 'post.hidden != false' -%}

<hr class="contrast footer-hr">
  <div class="post-list">
    <ul class="content-listing">
      <a class="posting-list" href="https://zero-real.github.io/" target="_blank">
        <p class="posting-list">ZAP: Pretraining Knows What, Simulation Teaches How — Zero-shot sim-to-real reinforcement learning for robotic manipulation.</p>
      </a>
      <a class="posting-list" href="https://github.com/salmanmohammadi/nanocode" target="_blank">
        <p class="posting-list">nanocode: the best Claude Code that $200 can buy. An end-to-end pretraining, SFT, and DPO library written in pure JAX for TPUs.</p>
      </a>
      {% for post in posts %}
        {% if post.external_url %}
            <a class="posting-list" href="{{ post.external_url }}" target="_blank">
              <p class="posting-list">{{ post.title }}</p>
            </a>
          {% else %}
            <a class="posting-list" href="{{ post.url | prepend: site.baseurl }}"><p class="posting-list">{{ post.title }}</p></a>
        {% endif %}
      {% endfor %}
      <a class="posting-list" href="https://arxiv.org/abs/2605.21442" target="_blank">
        <p class="posting-list">torchtune: PyTorch native post-training library.</p>
      </a>
      <a class="posting-list" href="https://huggingface.co/blog/accelerate-nd-parallel" target="_blank">
        <p class="posting-list">Accelerate ND-Parallel: A guide to Efficient Multi-GPU Training</p>
      </a>
      <a class="posting-list" href="https://huggingface.co/blog/liger-grpo" target="_blank">
        <p class="posting-list">Liger GRPO meets TRL</p>
      </a>
      <a class="posting-list" href="https://huggingface.co/blog/axolotl-ai-co/training-llms-w-interpreter-feedback-wasm" target="_blank">
        <p class="posting-list">Training Large Language Models with Interpreter Feedback using WebAssembly</p>
      </a>
      <a class="posting-list" href="https://axolotlai.substack.com/p/process-reward-models" target="_blank">
        <p class="posting-list">Process Reward Models</p>
      </a>
        <br>
    </ul>
</div>
