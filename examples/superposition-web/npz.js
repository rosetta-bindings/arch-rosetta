// =============================================================================
//  Minimal NumPy .npz reader / writer, so the page shares its project files
//  with ../superposition (core.py writes them with np.savez_compressed, the
//  Python viewer reads what saveProjectNpz() writes).
//
//  Reader: zip (stored or deflated, zip64 extra fields), .npy v1-3, dtypes
//  f4/f8/i4/i8/u1/b1 and numpy unicode strings (<U, UTF-32). Inflation uses the
//  browser's DecompressionStream. Writer: stored (uncompressed) entries.
// =============================================================================
/* global SupCore */

async function inflateRaw(bytes) {
    const ds = new DecompressionStream("deflate-raw");
    const buf = await new Response(new Blob([bytes]).stream().pipeThrough(ds)).arrayBuffer();
    return new Uint8Array(buf);
}

/** -> Map(name without .npy -> {dtype, shape, data}) */
export async function readNpz(arrayBuffer) {
    const u8 = new Uint8Array(arrayBuffer), dv = new DataView(arrayBuffer);
    // end of central directory (+ zip64 locator)
    let eocd = -1;
    for (let i = u8.length - 22; i >= Math.max(0, u8.length - 65557); --i) {
        if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
    }
    if (eocd < 0) throw new Error("not a zip / npz file");
    let count = dv.getUint16(eocd + 10, true), cdOff = dv.getUint32(eocd + 16, true);
    if (cdOff === 0xffffffff || count === 0xffff) {
        const loc = eocd - 20;
        if (dv.getUint32(loc, true) !== 0x07064b50) throw new Error("bad zip64 locator");
        const z64 = Number(dv.getBigUint64(loc + 8, true));
        count = Number(dv.getBigUint64(z64 + 32, true));
        cdOff = Number(dv.getBigUint64(z64 + 48, true));
    }
    const out = new Map(), dec = new TextDecoder();
    let p = cdOff;
    for (let e = 0; e < count; ++e) {
        if (dv.getUint32(p, true) !== 0x02014b50) throw new Error("bad central directory");
        const method = dv.getUint16(p + 10, true);
        let csize = dv.getUint32(p + 20, true), usize = dv.getUint32(p + 24, true);
        const nlen = dv.getUint16(p + 28, true), xlen = dv.getUint16(p + 30, true), clen = dv.getUint16(p + 32, true);
        let lho = dv.getUint32(p + 42, true);
        const name = dec.decode(u8.subarray(p + 46, p + 46 + nlen));
        // zip64 extra field: the 0xffffffff values follow in order usize, csize, offset
        for (let x = p + 46 + nlen; x < p + 46 + nlen + xlen;) {
            const id = dv.getUint16(x, true), sz = dv.getUint16(x + 2, true);
            if (id === 0x0001) {
                let q = x + 4;
                if (usize === 0xffffffff) { usize = Number(dv.getBigUint64(q, true)); q += 8; }
                if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(q, true)); q += 8; }
                if (lho === 0xffffffff) { lho = Number(dv.getBigUint64(q, true)); }
            }
            x += 4 + sz;
        }
        p += 46 + nlen + xlen + clen;
        const start = lho + 30 + dv.getUint16(lho + 26, true) + dv.getUint16(lho + 28, true);
        const raw = u8.subarray(start, start + csize);
        const data = method === 0 ? raw.slice() : method === 8 ? await inflateRaw(raw) : null;
        if (!data) throw new Error(`${name}: unsupported zip compression ${method}`);
        out.set(name.replace(/\.npy$/, ""), parseNpy(data));
    }
    return out;
}

function parseNpy(u8) {
    if (u8[0] !== 0x93 || String.fromCharCode(...u8.subarray(1, 6)) !== "NUMPY") throw new Error("not a .npy");
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const major = u8[6], hlen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
    const hstart = major === 1 ? 10 : 12;
    const header = new TextDecoder().decode(u8.subarray(hstart, hstart + hlen));
    const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
    if (/'fortran_order':\s*True/.test(header)) throw new Error("fortran-ordered arrays are not supported");
    const shape = /'shape':\s*\(([^)]*)\)/.exec(header)[1].split(",").map((s) => s.trim()).filter(Boolean).map(Number);
    const body = u8.slice(hstart + hlen); // aligned copy
    const kind = descr.slice(1, 2), size = +descr.slice(2);
    if (descr[0] === ">") throw new Error(`big-endian dtype ${descr}`);
    let data;
    if (kind === "f" && size === 8) data = new Float64Array(body.buffer);
    else if (kind === "f" && size === 4) data = new Float32Array(body.buffer);
    else if (kind === "i" && size === 4) data = new Int32Array(body.buffer);
    else if (kind === "i" && size === 8) data = Int32Array.from(new BigInt64Array(body.buffer), Number);
    else if ((kind === "u" || kind === "b") && size === 1) data = body;
    else if (kind === "U") { // numpy unicode, UTF-32LE, NUL padded
        const cp = new Uint32Array(body.buffer);
        let n = cp.length;
        while (n && cp[n - 1] === 0) n--;
        data = String.fromCodePoint(...cp.subarray(0, n));
    } else throw new Error(`unsupported dtype ${descr}`);
    return { dtype: descr, shape, data };
}

/** A project (SupCore.makeProject) from the contents of a .npz file. */
export async function loadProjectNpz(arrayBuffer) {
    const z = await readNpz(arrayBuffer);
    const get = (k) => { const a = z.get(k); if (!a) throw new Error(`'${k}' missing from the project file`); return a.data; };
    const meta = JSON.parse(get("meta"));
    const faults = meta.spec.faults.map((_, i) => ({ V: get(`fault${i}_V`), T: get(`fault${i}_T`) }));
    const grids = meta.grids.map((_, gi) => ({
        points: get(`grid${gi}_points`), displ: Float32Array.from(get(`grid${gi}_displ`)),
        stress: Float32Array.from(get(`grid${gi}_stress`)),
    }));
    return SupCore.makeProject(meta, faults, Float64Array.from(get("fault_burgers")), grids);
}

// ----------------------------------------------------------------------------- writer
const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; ++n) {
        let c = n;
        for (let k = 0; k < 8; ++k) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
        t[n] = c >>> 0;
    }
    return t;
})();
function crc32(u8) {
    let c = 0xffffffff;
    for (let i = 0; i < u8.length; ++i) c = CRC_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}

function npyBytes(descr, shape, bytes) {
    let header = `{'descr': '${descr}', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
    const pad = 64 - ((10 + header.length + 1) % 64);
    header += " ".repeat(pad % 64) + "\n";
    const out = new Uint8Array(10 + header.length + bytes.byteLength);
    out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
    new DataView(out.buffer).setUint16(8, header.length, true);
    for (let i = 0; i < header.length; ++i) out[10 + i] = header.charCodeAt(i);
    out.set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), 10 + header.length);
    return out;
}

function npyString(s) {
    const cps = Uint32Array.from(Array.from(s, (c) => c.codePointAt(0)));
    return npyBytes(`<U${cps.length}`, [], cps);
}

/** Uncompressed zip of {name: Uint8Array} -> Blob */
function zipStore(files) {
    const enc = new TextEncoder(), parts = [], central = [];
    let offset = 0;
    for (const [name, data] of Object.entries(files)) {
        const nb = enc.encode(name), crc = crc32(data);
        const lh = new DataView(new ArrayBuffer(30));
        lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true);
        lh.setUint32(14, crc, true); lh.setUint32(18, data.length, true); lh.setUint32(22, data.length, true);
        lh.setUint16(26, nb.length, true);
        const ch = new DataView(new ArrayBuffer(46));
        ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true);
        ch.setUint32(16, crc, true); ch.setUint32(20, data.length, true); ch.setUint32(24, data.length, true);
        ch.setUint16(28, nb.length, true); ch.setUint32(42, offset, true);
        parts.push(lh, nb, data);
        central.push(ch, nb);
        offset += 30 + nb.length + data.length;
    }
    const cdSize = central.reduce((s, x) => s + x.byteLength, 0), n = Object.keys(files).length;
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true); end.setUint16(8, n, true); end.setUint16(10, n, true);
    end.setUint32(12, cdSize, true); end.setUint32(16, offset, true);
    return new Blob([...parts, ...central, end], { type: "application/zip" });
}

/** A project -> .npz Blob in the layout of core.py (readable by viewer.py). */
export function saveProjectNpz(prj) {
    const nb = prj.bases.length, files = {};
    files["meta.npy"] = npyString(JSON.stringify(prj.meta));
    files["fault_burgers.npy"] = npyBytes("<f8", [nb, prj.ntot, 3], prj.faultBurgers);
    prj.faults.forEach((f, i) => {
        files[`fault${i}_V.npy`] = npyBytes("<f8", [f.V.length / 3, 3], f.V);
        files[`fault${i}_T.npy`] = npyBytes("<i4", [f.T.length / 3, 3], f.T);
    });
    prj.grids.forEach((g, gi) => {
        files[`grid${gi}_points.npy`] = npyBytes("<f8", [g.n, 3], g.points);
        files[`grid${gi}_displ.npy`] = npyBytes("<f4", [nb, g.n, 3], g.displ);
        files[`grid${gi}_stress.npy`] = npyBytes("<f4", [nb, g.n, 6], g.stress);
    });
    return zipStore(files);
}
