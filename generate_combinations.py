import sys


DEFAULT_CHARACTERS = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
CUDA_THREADS = 256


def encode_number(value, width, base):
    digits = [0] * width
    for pos in range(width - 1, -1, -1):
        value, digits[pos] = divmod(value, base)
    if value:
        raise ValueError("Nilai endpoint lebih panjang dari lebar suffix.")
    return digits


def parse_digits(text, index, label):
    try:
        return [index[char] for char in text]
    except KeyError as error:
        raise ValueError(f"{label} mengandung karakter {error.args[0]!r} yang tidak ada di alfabet.") from error


def digits_to_number(digits, base):
    number = 0
    for digit in digits:
        number = number * base + digit
    return number


def write_cpu(output, prefix, digits, end_number, alphabet, chunk_bytes):
    base = len(alphabet)
    prefix_bytes = prefix.encode("ascii")
    table = alphabet.encode("ascii") + bytes(256 - base)
    chunk = bytearray()
    start_number = digits_to_number(digits, base)

    while start_number <= end_number:
        chunk.extend(prefix_bytes)
        chunk.extend(bytes(digits).translate(table))
        chunk.append(10)
        if len(chunk) >= chunk_bytes:
            output.write(chunk)
            chunk.clear()

        start_number += 1
        position = len(digits) - 1
        while position >= 0:
            digits[position] += 1
            if digits[position] < base:
                break
            digits[position] = 0
            position -= 1

    if chunk:
        output.write(chunk)


def write_cuda(output, prefix, start_digits, end_number, alphabet, chunk_bytes):
    try:
        import numpy as np
        from numba import cuda, uint8
    except ImportError as error:
        raise RuntimeError(
            "Mode CUDA memerlukan Numba dan NumPy. Di venv jalankan: "
            "python -m pip install numba numpy"
        ) from error

    if not cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia. Periksa GPU NVIDIA, driver, dan instalasi Numba.")

    base = len(alphabet)
    prefix_bytes = prefix.encode("ascii")
    alphabet_device = cuda.to_device(np.frombuffer(alphabet.encode("ascii"), dtype=np.uint8))
    start_device = cuda.to_device(np.asarray(start_digits, dtype=np.int32))
    row_width = len(prefix_bytes) + len(start_digits) + 1
    # Batas chunk GPU supaya ukuran blok tetap masuk akal pada GPU dengan VRAM kecil.
    capacity = max(1, min(chunk_bytes // row_width, 1_000_000))
    result_device = cuda.device_array((capacity, row_width), dtype=np.uint8)
    prefix_device = cuda.to_device(np.frombuffer(prefix_bytes, dtype=np.uint8))

    @cuda.jit
    def make_rows(first_offset, count, base_value, suffix_width, fixed_prefix,
                  fixed_width, chars, start, result):
        item = cuda.grid(1)
        if item < count:
            for col in range(fixed_width):
                result[item, col] = fixed_prefix[col]
            carry = first_offset + item
            for col in range(suffix_width - 1, -1, -1):
                value = start[col] + carry
                result[item, fixed_width + col] = chars[value % base_value]
                carry = value // base_value
            result[item, fixed_width + suffix_width] = 10

    start_number = digits_to_number(start_digits, base)
    total = end_number - start_number + 1
    offset = 0
    while offset < total:
        count = min(capacity, total - offset)
        blocks = (count + CUDA_THREADS - 1) // CUDA_THREADS
        make_rows[blocks, CUDA_THREADS](
            offset, count, base, len(start_digits), prefix_device,
            len(prefix_bytes), alphabet_device, start_device, result_device,
        )
        output.write(result_device[:count].copy_to_host().tobytes())
        offset += count


def main():
    print("Masukkan prefix tetap dan batas suffix yang akan dihitung.")
    prefix = input("Prefix tetap: ").strip()
    start_suffix = input("Suffix start: ").strip()
    end_suffix = input("Suffix end: ").strip()
    alphabet = input("Alfabet (Enter untuk Base58 standar): ").strip() or DEFAULT_CHARACTERS

    if not prefix or not start_suffix or not end_suffix:
        print("Prefix dan kedua suffix tidak boleh kosong.")
        return
    if len(start_suffix) != len(end_suffix):
        print("Panjang suffix start dan end harus sama.")
        return
    if len(set(alphabet)) != len(alphabet) or not alphabet.isascii():
        print("Alfabet harus berisi karakter ASCII unik.")
        return
    if not alphabet:
        print("Alfabet tidak boleh kosong.")
        return
    try:
        start_digits = parse_digits(start_suffix, {c: i for i, c in enumerate(alphabet)}, "Suffix start")
        end_digits = parse_digits(end_suffix, {c: i for i, c in enumerate(alphabet)}, "Suffix end")
        prefix.encode("ascii")
    except (ValueError, UnicodeEncodeError) as error:
        print(f"Input tidak valid: {error}")
        return

    base = len(alphabet)
    start_number = digits_to_number(start_digits, base)
    end_number = digits_to_number(end_digits, base)
    if start_number > end_number:
        print("Suffix start harus berada sebelum atau sama dengan suffix end menurut urutan alfabet.")
        return

    device = input("Perangkat [cpu/cuda] (default cpu): ").strip().lower() or "cpu"
    if device not in {"cpu", "cuda"}:
        print("Pilih cpu atau cuda.")
        return
    path = input("File output (wajib disarankan; kosong = terminal): ").strip()
    try:
        chunk_mib = int(input("Buffer MiB (default 64): ").strip() or "64")
    except ValueError:
        print("Ukuran buffer harus berupa angka.")
        return
    if chunk_mib < 1:
        print("Ukuran buffer minimal 1 MiB.")
        return

    total = end_number - start_number + 1
    chunk_bytes = chunk_mib * 1024 * 1024
    output = open(path, "wb", buffering=chunk_bytes) if path else sys.stdout.buffer
    if path:
        print(f"Menghasilkan {total:,} baris ke {path} menggunakan {device.upper()}...", file=sys.stderr)
    else:
        output.write(f"Menghasilkan {total:,} baris...\n".encode())

    try:
        if device == "cuda":
            write_cuda(output, prefix, start_digits, end_number, alphabet, chunk_bytes)
        else:
            write_cpu(output, prefix, start_digits, end_number, alphabet, chunk_bytes)
    except RuntimeError as error:
        print(f"Gagal menjalankan {device.upper()}: {error}", file=sys.stderr)
    finally:
        output.flush()
        if path:
            output.close()


if __name__ == "__main__":
    main()
