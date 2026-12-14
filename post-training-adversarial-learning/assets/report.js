'use strict';
const styles = getComputedStyle(document.documentElement);
const color = name => styles.getPropertyValue(name).trim();
if (window.mermaid) {
  mermaid.initialize({
    startOnLoad: false, securityLevel: 'strict', theme: 'base',
    themeVariables: {
      fontFamily: styles.getPropertyValue('--font').trim(),
      primaryColor: color('--soft'), primaryTextColor: color('--ink'),
      primaryBorderColor: color('--accent'), lineColor: color('--muted'),
      secondaryColor: color('--bg'), tertiaryColor: color('--bg2'),
      background: color('--bg2')
    },
    flowchart: { useMaxWidth: true, htmlLabels: false, curve: 'linear' }
  });
  mermaid.run({querySelector: '.mermaid'}).catch(() => {
    document.querySelectorAll('.mermaid').forEach(el => {
      if (!el.querySelector('svg')) el.textContent = '结构图未能渲染；请阅读下方对应表格，内容一致。';
    });
  });
}
const navLinks = [...document.querySelectorAll('nav a')];
if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    const visible = entries.filter(entry => entry.isIntersecting);
    if (!visible.length) return;
    const id = visible[0].target.id;
    navLinks.forEach(link => {
      const active = link.hash === `#${id}`;
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }, {rootMargin: '-8% 0px -65% 0px'});
  document.querySelectorAll('main > section, .sources').forEach(section => observer.observe(section));
}
const attempted = new Map();
document.querySelectorAll('.quiz').forEach(quiz => {
  quiz.querySelector('button').addEventListener('click', () => {
    const choice = quiz.querySelector('input:checked');
    const feedback = quiz.querySelector('.feedback');
    feedback.hidden = false;
    if (!choice) {
      feedback.textContent = '请先选择一项，再查看判断依据。';
      return;
    }
    const correct = choice.value === quiz.dataset.correct;
    attempted.set(quiz.id, correct);
    feedback.replaceChildren();
    const verdict = document.createElement('p');
    const emphasis = document.createElement('strong');
    emphasis.textContent = correct ? '这个起点合理。' : '建议重新检查失败发生在哪一层。';
    verdict.append(emphasis);
    feedback.append(verdict, quiz.querySelector('.print-answer').cloneNode(true));
    feedback.lastElementChild.className = 'answer-content';
    document.querySelector('#score').textContent =
      `已练习 ${attempted.size} / 6 场景，当前 ${[...attempted.values()].filter(Boolean).length} 项选择与建议一致。`;
  });
});
document.querySelector('#export-cards').addEventListener('click', () => {
  let content = '# 后训练选型与持续对抗：个人证据卡\n\n填写内容由本人核验；未填写项保留为“待补证据”。\n\n';
  document.querySelectorAll('.worksheet').forEach(card => {
    content += `## ${card.querySelector('h3').textContent}\n\n`;
    card.querySelectorAll('label').forEach(label => {
      content += `### ${label.querySelector('span').textContent}\n\n${label.querySelector('textarea').value.trim() || '待补证据'}\n\n`;
    });
  });
  const url = URL.createObjectURL(new Blob([content], {type: 'text/markdown;charset=utf-8'}));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = '后训练与持续对抗-个人证据卡.md';
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  document.querySelector('#export-status').textContent = '已发起 Markdown 下载；请查看浏览器下载记录。';
});
