// Use the URL fragment as the selected paper item, so every view can be cited directly.
(() => {
    const articles = Array.from(document.querySelectorAll('[data-art]'));
    const keys = articles.map(node => node.dataset.art);
    const categories = Array.from(document.querySelectorAll('[data-category]'));
    const lists = Array.from(document.querySelectorAll('[data-group]'));
    const links = Array.from(document.querySelectorAll('[data-key]'));
    const select = document.getElementById('pick');
    const toc = document.querySelector('.contents');
    const last = { fig: 'fig1', tab: 'tab1' };
    let init = true;
    links.forEach(el => { el.href = '#' + el.dataset.key; });
    function show() {
        const key = keys.includes(location.hash.slice(1)) ? location.hash.slice(1) : keys[0];
        const group = key.slice(0, 3);
        last[group] = key;
        const index = keys.indexOf(key);
        categories.forEach(btn => btn.setAttribute('aria-pressed', String(group === btn.dataset.category)));
        lists.forEach(list => { list.hidden = group !== list.dataset.group; });
        links.forEach(link => {
            if (link.dataset.key === key) link.setAttribute('aria-current', 'page');
            else link.removeAttribute('aria-current');
        });
        articles.forEach((article, i) => { article.hidden = index !== i; });
        const cur = articles[index];
        select.value = key;
        const item = (group === 'fig' ? 'Figure ' : 'Table ') + key.slice(3);
        document.title = item + ' · ' + cur.querySelector('h2').textContent + ' · MetaphorStar';
        document.getElementById('count').textContent = item + ' of ' + (group === 'fig' ? 8 : 21);
        for (const [id, delta] of [['prev', -1], ['next', 1]]) {
            const button = document.getElementById(id);
            const target = keys[index + delta];
            if (target) button.href = '#' + target;
            else button.removeAttribute('href');
        }
        if (toc.clientHeight) {
            const itemRect = links[index].getBoundingClientRect();
            const container = toc.getBoundingClientRect();
            if (itemRect.bottom > container.bottom) toc.scrollTop += itemRect.bottom - container.bottom;
            if (itemRect.top < container.top) toc.scrollTop += itemRect.top - container.top;
        }
        if (!init && window.scrollY > 4) window.scrollTo(0, 0);
        init = false;
    }
    categories.forEach(btn => btn.addEventListener('click', () => { location.hash = last[btn.dataset.category]; }));
    select.addEventListener('change', () => { location.hash = select.value; });
    window.addEventListener('hashchange', show);
    document.documentElement.classList.add('enhanced');
    show();
})();
