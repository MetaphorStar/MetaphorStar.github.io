// The static document contains every score, even with JavaScript disabled.
const select = (root, query) => Array.from(root.querySelectorAll(query));
const comparison = document.getElementById('comparison');
const models = select(comparison, 'tbody tr');
const headings = select(comparison, 'thead button');
const modes = select(document.getElementById('scope'), 'button');

function showModels(mode) {
    modes.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.mode === mode)));
    models.forEach(row => { row.hidden = mode === 'focus' && row.dataset.focus === '0'; });
}
modes.forEach(button => button.addEventListener('click', () => showModels(button.dataset.mode)));
showModels('focus');

for (const button of headings) {
    button.addEventListener('click', () => {
        const index = Number(button.dataset.col);
        const header = button.parentElement;
        const previous = header.getAttribute('aria-sort');
        const ascending = previous ? previous === 'descending' : index === 0;
        headings.forEach(other => other.parentElement.removeAttribute('aria-sort'));
        header.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
        const rows = models.slice().sort((a, b) => {
            const x = a.cells[index].textContent;
            const y = b.cells[index].textContent;
            const difference = index === 0 ? x.localeCompare(y, 'en', {numeric: true}) : parseFloat(x) - parseFloat(y);
            return ascending ? difference : -difference;
        });
        comparison.tBodies[0].append(...rows);
    });
}

for (const control of document.querySelectorAll('[data-switch]')) {
    const options = select(control, 'button');
    const views = select(document, '[data-panel="' + control.dataset.switch + '"]');
    const toggle = selected => {
        options.forEach(option => option.setAttribute('aria-pressed', String(option === selected)));
        views.forEach(view => { view.hidden = view.dataset.index !== selected.dataset.option; });
    };
    options.forEach(option => option.addEventListener('click', () => toggle(option)));
    const startWithQuiz = control.dataset.switch === 'comic' && (location.hash === '#comic-quiz' ||
        (window.matchMedia('(max-width: 680px)').matches && location.hash !== '#fig-teaser'));
    toggle(startWithQuiz ? options[1] : options.find(b => b.getAttribute('aria-pressed') === 'true'));
}

const copy = document.getElementById('copy');
copy.addEventListener('click', async () => {
    const bib = document.getElementById('bibtex');
    try {
        await navigator.clipboard.writeText(bib.textContent);
        copy.textContent = 'Copied';
    } catch {
        const range = document.createRange();
        range.selectNodeContents(bib);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        copy.textContent = 'Select & copy';
    }
    setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 2200);
});

const links = select(document, 'nav a:not(.brand)');
const sections = links.map(link => document.querySelector(link.hash));
let pending = false;
function refreshNav() {
    pending = false;
    const bottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
    let current = -1;
    sections.forEach((section, index) => {
        if (section.getBoundingClientRect().top <= 132 || bottom) current = index;
    });
    links.forEach((link, i) => {
        if (i === current) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
    });
}
function onScroll() {
    if (!pending) window.requestAnimationFrame(refreshNav);
    pending = true;
}
window.addEventListener('scroll', onScroll, {passive: true});
window.addEventListener('resize', onScroll);
refreshNav();
function openAnchor() {
    const target = document.getElementById(location.hash.slice(1));
    if (target && target.tagName === 'DETAILS') target.open = true;
    if (target && target.dataset.panel === 'comic') {
        document.querySelector('[data-switch="comic"] [data-option="' + target.dataset.index + '"]').click();
        target.scrollIntoView({block: 'start'});
    }
}
window.addEventListener('hashchange', openAnchor);
openAnchor();
document.documentElement.classList.add('enhanced');

// Center one panel at each stop, including when users swipe directly.
const methodFrame = document.getElementById('method-scroll');
const methodSteps = select(document, '.method-steps button');
const stops = select(methodFrame, '.enlarge > span');
function scrollStop(stop) {
    const middle = stop.offsetLeft + stop.offsetWidth / 2 - methodFrame.clientWidth / 2;
    return Math.max(0, Math.min(middle, methodFrame.scrollWidth - methodFrame.clientWidth));
}
function updateStep() {
    const distances = stops.map(stop => Math.abs(scrollStop(stop) - methodFrame.scrollLeft));
    const selected = distances.indexOf(Math.min(...distances));
    methodSteps.forEach((button, i) => button.setAttribute('aria-pressed', String(i === selected)));
}
methodSteps.forEach((button, i) => button.addEventListener('click', () => {
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    methodFrame.scrollTo({left: scrollStop(stops[i]), behavior: reducedMotion ? 'auto' : 'smooth'});
}));
methodFrame.addEventListener('scroll', updateStep, {passive: true});
window.addEventListener('resize', updateStep);
updateStep();
