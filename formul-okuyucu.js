// Formül okuyucu (deneme): fotoğraftaki formülü LaTeX'e çevirir. Model öğrencinin cihazında çalışır (WebGPU/WASM).
// Model: alephpi/FormulaNet (Texo projesi, ~20M parametre, ilk kullanımda ~80 MB iner) — LİSANS: AGPL-3.0.
// Bu dosya kendi yazdığımız koddur; modelin beklediği ön işleme (gri, ters renk denetimi, kenar kırpma,
// 384×384 ortalanmış, ortalama 0.7931 / sapma 0.1738) Texo belgelerinden alınan değerlerle uygulanır.
const KUTUPHANE = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5";
const MODEL = "alephpi/FormulaNet";
let hazir = null;

export function yukle(ilerleme = () => {}) {
  if (hazir) return hazir;
  hazir = (async () => {
    const t = await import(KUTUPHANE);
    t.env.allowLocalModels = false;
    const model = await t.VisionEncoderDecoderModel.from_pretrained(MODEL, { dtype: "fp32", progress_callback: ilerleme });
    const tokenizer = await t.PreTrainedTokenizer.from_pretrained(MODEL);
    return { t, model, tokenizer };
  })();
  hazir.catch(() => (hazir = null));
  return hazir;
}

async function onIsle(dosya) {
  const bmp = await createImageBitmap(dosya);
  const c = new OffscreenCanvas(bmp.width, bmp.height), x = c.getContext("2d");
  x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height); x.drawImage(bmp, 0, 0);
  const { data, width: W, height: H } = x.getImageData(0, 0, c.width, c.height);
  let gri = new Uint8ClampedArray(W * H);
  for (let i = 0; i < W * H; i++) gri[i] = Math.round(0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]);
  // Koyu zemin açık yazıysa renkleri çevir
  let koyu = 0; for (const v of gri) if (v < 200) koyu++;
  if (koyu >= gri.length - koyu) gri = gri.map((v) => 255 - v);
  // Yazının çevresinden kırp
  let mn = 255, mx = 0; for (const v of gri) { if (v < mn) mn = v; if (v > mx) mx = v; }
  let x0 = W, y0 = H, x1 = 0, y1 = 0;
  if (mx > mn) for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) if (((gri[y * W + xx] - mn) / (mx - mn)) * 255 < 200) { if (xx < x0) x0 = xx; if (xx > x1) x1 = xx; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 <= x0 || y1 <= y0) { x0 = 0; y0 = 0; x1 = W; y1 = H; }
  const kw = x1 - x0, kh = y1 - y0;
  const kaynak = new OffscreenCanvas(kw, kh), kx = kaynak.getContext("2d"), kimg = kx.createImageData(kw, kh);
  for (let y = 0; y < kh; y++) for (let xx = 0; xx < kw; xx++) { const v = gri[(y + y0) * W + xx + x0], j = (y * kw + xx) * 4; kimg.data[j] = kimg.data[j + 1] = kimg.data[j + 2] = v; kimg.data[j + 3] = 255; }
  kx.putImageData(kimg, 0, 0);
  // 384×384: kısa kenar 384'e, sığmazsa küçült; siyah zemine ortala
  let olcek = 384 / Math.min(kw, kh), nw = Math.round(kw * olcek), nh = Math.round(kh * olcek);
  if (nw > 384 || nh > 384) { const r = Math.min(384 / nw, 384 / nh); nw = Math.round(nw * r); nh = Math.round(nh * r); }
  const son = new OffscreenCanvas(384, 384), sx = son.getContext("2d");
  sx.fillStyle = "#000"; sx.fillRect(0, 0, 384, 384); sx.drawImage(kaynak, Math.floor((384 - nw) / 2), Math.floor((384 - nh) / 2), nw, nh);
  const p = sx.getImageData(0, 0, 384, 384).data, dizi = new Float32Array(384 * 384);
  for (let i = 0; i < dizi.length; i++) dizi[i] = (p[i * 4] / 255 - 0.7931) / 0.1738;
  return dizi;
}

export async function oku(dosya, ilerleme) {
  const { t, model, tokenizer } = await yukle(ilerleme);
  const dizi = await onIsle(dosya);
  const tek = new t.Tensor("float32", dizi, [1, 1, 384, 384]);
  const cikti = await model.generate({ inputs: t.cat([tek, tek, tek], 1) });
  return tokenizer.batch_decode(cikti, { skip_special_tokens: true })[0];
}
