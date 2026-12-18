// Print an HTML file to PDF with headless Chromium. Usage: node md2pdf.js in.html out.pdf
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const [, , input, output, lang = 'en'] = process.argv;
  // Footer words per language; add a line here for a new translation.
  const words = {
    en: ['Latest version', 'page', 'of'],
    pt: ['Versão mais recente', 'página', 'de'],
    ro: ['Cea mai nouă versiune', 'pagina', 'din'],
  }[lang] || ['Latest version', 'page', 'of'];
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + path.resolve(input));
  await page.pdf({
    path: output, format: 'A4', printBackground: true,
    margin: { top: '18mm', bottom: '18mm', left: '14mm', right: '14mm' },
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#888">' +
      words[0] + ': github.com/JorgeValente/ai-primer · ' + words[1] + ' <span class="pageNumber"></span> ' + words[2] + ' <span class="totalPages"></span></div>',
  });
  await browser.close();
})();
