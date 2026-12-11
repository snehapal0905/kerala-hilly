// Thrissur: 5 neighbouring hilly villages – change check 2025 → 2026
// Villages: Arangottukara, Pallur, Thalassery, Pilakkad, Varavoor (Thrissur district, one connected block ~24 km²)
// Patches = candidate changes. Colour = result vs Claude's check of Esri Wayback photos (before 3 Feb 2025, after 5 May 2026).
// TP green = flagged & real | FP red = flagged, no change | FN orange = real, missed | TN grey = no change, not flagged | UNSURE magenta

var V = ee.FeatureCollection('projects/dynamic-baseline/assets/thrissur5/villages');
var P = ee.FeatureCollection('projects/dynamic-baseline/assets/thrissur5/patches');
var AOI = V.geometry().bounds().buffer(300);

// ---------- satellite layers (the same data the models use) ----------
var S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(AOI)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 35))
  .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf'])
  .map(function (im) { return im.updateMask(im.select('cs_cdf').gte(0.6)); });
function s2(a, b) { return S2.filterDate(a, b).select(['B4', 'B3', 'B2', 'B8', 'B11']).median().clip(AOI); }
var s2Before = s2('2024-11-01', '2025-04-01'), s2After = s2('2025-11-01', '2026-04-01');
var DW = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(AOI).select('built');
var dwRise = DW.filterDate('2025-11-01', '2026-04-01').mean().subtract(DW.filterDate('2024-11-01', '2025-04-01').mean()).clip(AOI);
var ndvi = function (im) { return im.normalizedDifference(['B8', 'B4']); };

Map.setOptions('SATELLITE');
Map.centerObject(V, 14);
var rgb = {bands: ['B4', 'B3', 'B2'], min: 0, max: 1800, gamma: 1.2};
Map.addLayer(s2Before, rgb, 'Sentinel-2 BEFORE (Nov 2024 – Mar 2025)', false);
Map.addLayer(s2After, rgb, 'Sentinel-2 AFTER (Nov 2025 – Mar 2026)', false);
Map.addLayer(ndvi(s2After), {min: 0.2, max: 0.85, palette: ['#a6611a', '#f5f5f5', '#1b7837']}, 'Greenness (NDVI) AFTER', false);
Map.addLayer(dwRise, {min: -0.2, max: 0.3, palette: ['#2166ac', '#f7f7f7', '#b2182b']}, 'Dynamic World built-up rise', false);
Map.addLayer(ee.Image().paint(V, 0, 3), {palette: ['white']}, 'Village boundaries');

// ---------- result layer ----------
var COL = {TP: '00c800', FP: 'ff0000', FN: 'ffa500', TN: 'b4b4b4', UNSURE: 'ff00ff'};
var NAMES = {TP: 'TP – flagged, real change (correct)', FP: 'FP – flagged, no change (false alarm)', FN: 'FN – real change missed',
             TN: 'TN – no change, not flagged (correct)', UNSURE: 'Unsure – photo not clear'};
var OPTS = {'Simple-5 ≥ 0.7 (main)': 'r_s5_07', 'Simple-5 ≥ 0.5': 'r_s5_05', 'RF-21 ≥ 0.5': 'r_rf21_05', 'RF-21 ≥ 0.7': 'r_rf21_07', 'RF5 ≥ 0.5': 'r_rf5_05', 'RF5 ≥ 0.7': 'r_rf5_07'};
var resLayer = null, field = 'r_s5_07';
function styled(f) {
  return ee.ImageCollection(Object.keys(COL).map(function (k) {
    return P.filter(ee.Filter.eq(f, k)).style({color: COL[k], fillColor: COL[k] + (k === 'TN' ? '55' : '88'), width: 2});
  })).mosaic();
}
function draw() {
  if (resLayer) Map.layers().remove(resLayer);
  resLayer = ui.Map.Layer(styled(field), {}, 'Result: ' + field);
  Map.layers().add(resLayer);
  updateCounts();
}

// ---------- side panel ----------
var panel = ui.Panel({style: {width: '360px', padding: '8px'}});
panel.add(ui.Label('Thrissur: 5 neighbouring hilly villages', {fontWeight: 'bold', fontSize: '17px', color: '#12357a'}));
panel.add(ui.Label('Arangottukara, Pallur, Thalassery, Pilakkad, Varavoor. 178 candidate patches, every one checked against Wayback photos (before 3 Feb 2025, after 5 May 2026).', {fontSize: '12px'}));
panel.add(ui.Label('Model and threshold', {fontWeight: 'bold', margin: '10px 8px 2px'}));
panel.add(ui.Select({items: Object.keys(OPTS), value: 'Simple-5 ≥ 0.7 (main)', onChange: function (k) { field = OPTS[k]; draw(); }, style: {stretch: 'horizontal'}}));
Object.keys(COL).forEach(function (k) {
  panel.add(ui.Panel([ui.Label('', {backgroundColor: '#' + COL[k], padding: '8px', margin: '4px 8px 4px 8px'}), ui.Label(NAMES[k], {fontSize: '12px', margin: '4px 0'})], ui.Panel.Layout.flow('horizontal')));
});
var counts = ui.Label('…', {fontSize: '13px', whiteSpace: 'pre', fontFamily: 'monospace'});
panel.add(ui.Label('Counts (all 5 villages)', {fontWeight: 'bold', margin: '10px 8px 2px'})); panel.add(counts);
function updateCounts() {
  counts.setValue('counting…');
  var vill = ['Arangottukara', 'Pallur', 'Pilakkad', 'Thalassery', 'Varavoor'];
  ee.Dictionary({all: P.aggregate_histogram(field), per: ee.Dictionary.fromLists(vill, vill.map(function (v) { return P.filter(ee.Filter.eq('village', v)).aggregate_histogram(field); }))})
    .evaluate(function (d) {
      var g = function (h, k) { return h[k] || 0; };
      var line = function (n, h) { var tp = g(h, 'TP'), fp = g(h, 'FP'), fn = g(h, 'FN'), tn = g(h, 'TN');
        return (n + '              ').slice(0, 14) + ('  ' + tp).slice(-3) + ('  ' + fp).slice(-4) + ('  ' + fn).slice(-4) + ('   ' + tn).slice(-5) +
          '   P ' + (tp + fp ? Math.round(100 * tp / (tp + fp)) + '%' : '-') + '  R ' + (tp + fn ? Math.round(100 * tp / (tp + fn)) + '%' : '-'); };
      var s = 'village         TP  FP  FN   TN\n' + line('ALL', d.all) + '\n' + vill.map(function (v) { return line(v, d.per[v]); }).join('\n');
      counts.setValue(s + '\nUnsure (left out): ' + g(d.all, 'UNSURE') + '\nP = precision, R = recall');
    });
}
var info = ui.Panel([ui.Label('Click a patch on the map to see its details.', {fontSize: '12px', color: '#555'})]);
panel.add(ui.Label('Patch details', {fontWeight: 'bold', margin: '10px 8px 2px'})); panel.add(info);
ui.root.insert(0, panel);

Map.onClick(function (c) {
  info.clear(); info.add(ui.Label('loading…'));
  var pt = ee.Geometry.Point([c.lon, c.lat]);
  P.filterBounds(pt.buffer(15)).first().evaluate(function (f) {
    info.clear();
    if (!f) { info.add(ui.Label('No patch here. Click inside a coloured patch.', {fontSize: '12px'})); return; }
    var p = f.properties;
    info.add(ui.Label(p.id + ' (' + p.village + ')', {fontWeight: 'bold'}));
    info.add(ui.Label('Photo check: ' + p.label + '   |   Result: ' + p[field], {fontSize: '12px'}));
    info.add(ui.Label('Scores: Simple-5 ' + p.s5.toFixed(2) + ' · RF-21 ' + p.rf21.toFixed(2) + ' · RF5 ' + p.rf5.toFixed(2), {fontSize: '12px'}));
    info.add(ui.Label('Size: ' + p.px + ' pixels (' + (p.px / 100).toFixed(2) + ' ha)', {fontSize: '12px'}));
    var wb = function (r) { return 'https://livingatlas.arcgis.com/wayback/#mapCenter=' + p.lon + '%2C' + p.lat + '%2C18&mode=explore&active=' + r; };
    info.add(ui.Label('Wayback photo BEFORE (Feb 2025)', {fontSize: '12px'}, wb(52304)));
    info.add(ui.Label('Wayback photo AFTER (May 2026)', {fontSize: '12px'}, wb(3692)));
    info.add(ui.Label('Google Earth (sharper, latest photo)', {fontSize: '12px'}, 'https://earth.google.com/web/@' + p.lat + ',' + p.lon + ',60a,350d,35y,0h,0t,0r'));
    Map.centerObject(ee.Feature(f), 18);
  });
});
draw();
