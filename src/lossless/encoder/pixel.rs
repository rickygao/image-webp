//! Packed `0xAARRGGBB` pixel helpers shared across VP8L encoding stages.

pub(crate) const fn pack_argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

pub(crate) const fn argb_alpha(argb: u32) -> u8 {
    (argb >> 24) as u8
}

pub(crate) const fn argb_red(argb: u32) -> u8 {
    (argb >> 16) as u8
}

pub(crate) const fn argb_green(argb: u32) -> u8 {
    (argb >> 8) as u8
}

pub(crate) const fn argb_blue(argb: u32) -> u8 {
    argb as u8
}

/// Per-channel wrapping subtraction `a - b` in packed `0xAARRGGBB` (SWAR).
pub(crate) const fn sub_pixels(a: u32, b: u32) -> u32 {
    let rb = ((a & 0x00ff_00ff) | 0x0100_0100).wrapping_sub(b & 0x00ff_00ff) & 0x00ff_00ff;
    let ag =
        (((a >> 8) & 0x00ff_00ff) | 0x0100_0100).wrapping_sub((b >> 8) & 0x00ff_00ff) & 0x00ff_00ff;
    rb | (ag << 8)
}

/// Per-channel wrapping addition `a + b` in packed `0xAARRGGBB` (SWAR).
pub(crate) const fn add_pixels(a: u32, b: u32) -> u32 {
    let rb = ((a & 0x00ff_00ff) + (b & 0x00ff_00ff)) & 0x00ff_00ff;
    let ag = (((a >> 8) & 0x00ff_00ff) + ((b >> 8) & 0x00ff_00ff)) & 0x00ff_00ff;
    rb | (ag << 8)
}

/// Per-channel floor average `(a + b) / 2` in packed `0xAARRGGBB` (SWAR).
pub(crate) const fn avg2_pixels(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) & 0xfefe_fefe) >> 1)
}
