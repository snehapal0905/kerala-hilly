import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RI
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
N = pd.read_csv('ntl_hilly5.csv', index_col=0); B = pd.read_csv('ob_hilly5_index2016.csv', index_col=0)
C = {'Maranalloor': '#3b6ea5', 'Puthoor': '#c0504d', 'Pilakkad': '#9bbb59', 'Velloor': '#8064a2', 'Thirumittacode': '#f79646'}
for df, fn, yl, tt in [(N, 'ntl.png', 'Average radiance (nW/cm2/sr)', 'Night lights (VIIRS), yearly median'),
                       (B, 'ob.png', 'Index (2016 = 100)', 'Building count (Open Buildings Temporal), 2016 = 100')]:
    fig, ax = plt.subplots(figsize=(7, 3)); 
    for v in C: ax.plot(df.index, df[v], marker='o', ms=3, label=v, color=C[v])
    ax.set_ylabel(yl, fontsize=8); ax.set_title(tt, fontsize=10); ax.legend(fontsize=7, frameon=False, ncol=5, loc='upper left')
    ax.spines[['top', 'right']].set_visible(False); ax.tick_params(labelsize=8); plt.tight_layout(); plt.savefig(fn, dpi=200); plt.close()
ss = getSampleStyleSheet(); H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=16, spaceAfter=4)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=12.5, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle('p', parent=ss['BodyText'], fontSize=9.8, leading=13.5); S = ParagraphStyle('s', parent=P, fontSize=8.3, leading=10.5, textColor=colors.HexColor('#555555'))
TC = ParagraphStyle('tc', parent=P, fontSize=8, leading=10)
def T(rows, w):
    rows = [[Paragraph(str(c), TC) for c in r] for r in rows]
    t = Table(rows, colWidths=w, hAlign='LEFT', repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef5')), ('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#bbbbbb')),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)])); return t
W = [33*mm, 42*mm, 25*mm, 24*mm, 50*mm]
E = [Paragraph('Measuring village economic growth: options beyond house counts', H1),
     Paragraph('Exploration only. Nothing has been built. 9 Dec 2026. Quick-look numbers use the 5 hilly villages: Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode.', S),
     Paragraph('Summary', H2),
     Paragraph('New buildings are one sign of growth, but in Kerala much new housing is paid for by Gulf remittances, so it does not always mean the local economy is growing. '
               'A better measure combines several signals: <b>night lights</b>, <b>built-up growth</b>, <b>land-use change</b> and <b>public data</b> such as MGNREGA demand and building permits. '
               'Two free satellite sources were checked on the hilly 5 villages. Both show a clear rise, so they are usable. Most administrative data is not open at village level and would need a request.', P),
     Paragraph('1. Satellite sources (all villages, regular updates)', H2),
     T([['Source', 'What it shows', 'Detail', 'Free / access', 'Verdict'],
        ['Night lights (VIIRS monthly)', 'Electricity use and night activity', '~500 m, monthly, 2014 to now', 'Free, in GEE', 'Usable. Clear trend (see section 3). Coarse for small villages; LED street lights can inflate growth.'],
        ['Built-up growth', 'New houses and buildings each year', 'Open Buildings Temporal 4 m, 2016-2023; our change model for 2025-26', 'Free, in GEE', 'Usable. Year-to-year noise; ends 2023, so our model fills the gap.'],
        ['Large new buildings', 'Shops, warehouses, schools, hospitals', 'Building size from Open Buildings', 'Free', 'Worth testing. A better sign of local business than houses.'],
        ['Land-use change', 'Paddy or plantation to built-up or fallow', 'Sentinel-2, 10 m, 2017 to now', 'Free, in GEE', 'Usable. Needs care: change can mean growth or decline.'],
        ['Crop intensity and health', 'Farm income proxy', 'Sentinel-2 NDVI time-series', 'Free', 'Weaker in Kerala (mostly plantations).'],
        ['Roads', 'New or paved roads', 'Sentinel-2, OSM history', 'Free', 'OSM is incomplete in villages.'],
        ['Meta Relative Wealth Index', 'Relative wealth', '2.4 km, one time point (about 2021)', 'Free (HDX)', 'Baseline only; does not show growth.']], W)]
E += [Paragraph('2. Public and administrative data', H2),
      T([['Source', 'What it shows', 'Level / time', 'Free / access', 'Verdict'],
         ['SHRUG (Development Data Lab)', 'Census 1991-2011, Economic Census firms 1990-2013, night lights, SECC consumption, roads', 'Every village, linked to village polygons', 'Free', 'Best for checking (validating) any index. Mostly old (to 2013).'],
         ['MGNREGA MIS', 'Households asking for work', 'Gram panchayat, yearly; monthly on the MIS', 'Public portal', 'Usable. Falling demand can mean better local jobs. Scheme name may have changed; confirm.'],
         ['K-SMART building permits', 'Approved new construction', 'All Kerala panchayats since Apr 2025; public "issued permit map"', 'No bulk download found', 'Very useful if IKM / LSGD shares data. Needs a request.'],
         ['Property registrations', 'Land sales, stamp duty', '315 sub-registrar offices (PEARL)', 'No public office-wise data found', 'Needs request to IG Registration.'],
         ['PMAY-G housing', 'Government houses built', 'Village, on PMAY MIS', 'Public portal', 'Shows welfare housing, not private growth.'],
         ['KSEB connections', 'New electricity connections', 'Section office', 'Not public', 'Needs request.'],
         ['Vehicle registrations', 'New vehicles', 'RTO (covers many villages)', 'Vahan dashboard', 'Too coarse for villages.'],
         ['Bank credit and deposits', 'Money flow', 'District (RBI)', 'Free', 'Too coarse.']], W),
      Paragraph('Sources checked online on 9 Dec 2026. "No bulk download found" means a search did not find one, not that it does not exist.', S)]
E += [Spacer(1, 4), Paragraph('3. Quick look: hilly 5 villages', H2),
      Paragraph('Feasibility check only. These are village averages and are not yet compared with any ground data.', S),
      RI('ntl.png', width=170*mm, height=73*mm),
      Paragraph(f'Night lights rose in every village. 2016 to 2025: Maranalloor {N.loc[2025,"Maranalloor"]/N.loc[2016,"Maranalloor"]:.1f}x, Puthoor {N.loc[2025,"Puthoor"]/N.loc[2016,"Puthoor"]:.1f}x, '
                f'Pilakkad {N.loc[2025,"Pilakkad"]/N.loc[2016,"Pilakkad"]:.1f}x, Thirumittacode {N.loc[2025,"Thirumittacode"]/N.loc[2016,"Thirumittacode"]:.1f}x, Velloor {N.loc[2025,"Velloor"]/N.loc[2016,"Velloor"]:.1f}x. '
                'Part of this rise may come from LED street lights and sensor changes, not only economic growth. 2026 uses Jan to Sep only.', P),
      RI('ob.png', width=170*mm, height=73*mm),
      Paragraph('Building count rose by 53-75% from 2016 to 2023 (Thirumittacode highest, Maranalloor lowest). The dip in 2020-21 and the jump in 2022 are probably model noise, '
                'so a 2-3 year average is safer than single years.', P),
      Paragraph('<b>Takeaway:</b> both sources show growth and differ between villages, so they can rank villages. The next question is whether the ranking matches ground data.', P)]
E += [Paragraph('4. What research says', H2),
      Paragraph('- The SHRUG paper (Asher et al.) uses night lights as a proxy for village activity but notes that night lights track growth over time much less well than they show differences between places.<br/>'
                '- Vogel et al. found that built-up area from daytime images finds about 10 times more local markets in India than night-light thresholds.<br/>'
                '- Several studies predict village census indicators (assets, housing, amenities) from Landsat images with machine learning, using census data to train and check.<br/>'
                '- So the usual method is: satellite signals, checked against census or survey data.', P),
      Paragraph('5. Possible plan (not started)', H2),
      Paragraph('<b>Step 1. Free satellite index.</b> For each village: night-light growth, built-up growth (Open Buildings to 2023, our model for 2025-26), share of large new buildings, and land-use change. About 1 week.<br/>'
                '<b>Step 2. Check it.</b> Compare the index with SHRUG (Census 2011, Economic Census firms, SECC consumption) for many Kerala villages. If it does not match ground data, it cannot be trusted.<br/>'
                '<b>Step 3. Add public data where available.</b> MGNREGA demand first (public), then permits and registrations if access is given.<br/>'
                '<b>Kerala note.</b> Separate remittance-driven housing from local business growth by giving more weight to large buildings, shops and jobs data than to house counts.', P),
      Paragraph('6. Questions for the lead', H2),
      Paragraph('1. What is the goal: rank villages by growth, track change each year, or explain why villages grow?<br/>'
                '2. Which area: only the villages we have, a district, or all of Kerala?<br/>'
                '3. Can we request K-SMART permits, registration, or KSEB data through the project?<br/>'
                '4. Is there ground data (survey or field visits) to check the index against?', P)]
SimpleDocTemplate('C:/Users/Sneha/Desktop/Village_Economic_Growth_Options.pdf', pagesize=A4, leftMargin=16*mm, rightMargin=16*mm, topMargin=15*mm, bottomMargin=15*mm,
                  title='Measuring village economic growth: options').build(E); print('ok')
