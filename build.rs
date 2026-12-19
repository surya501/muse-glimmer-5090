fn main() {
    println!("cargo:rerun-if-changed=kernels/muse_sm120a.ptx.xz");
}
