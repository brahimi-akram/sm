# Multimedia Mini Project Report

## Simplified MPEG-4 Video Encoder Pipeline

**Student:** BRAHIMI AKRAM  
**Matricule:** 212131095399

## a. Pipeline Description

The project takes a folder of sequential image frames in `.png` or `.jpg` format and compresses them into a single binary file. The decoder then reconstructs the frames from the compressed stream.

The implementation follows the five stages required in the assignment.

### 1. Pre-processing

Each input frame is read in BGR format and converted to YCbCr. This separates luminance from chrominance, which is useful for compression. The Cb and Cr channels can then be reduced using 4:2:0 chroma subsampling, decreasing the amount of stored color data while preserving most visual quality.

### 2. Intra-frame Coding

Frames selected as I-frames are encoded independently. Each plane is padded when needed, divided into 8x8 blocks, transformed using the discrete cosine transform, and quantized using JPEG-inspired luminance and chrominance quantization tables scaled by a quality factor.

During decoding, the process is inverted through dequantization followed by inverse DCT to reconstruct the approximate image content.

### 3. Inter-frame Coding

Frames selected as P-frames are predicted from the previous reconstructed frame. The Y channel is divided into 16x16 macroblocks. For each macroblock, block matching is performed within a search window using a three-step search strategy. The resulting motion vector is stored.

After motion estimation, the predicted block is subtracted from the current block to form a residual. Only this residual is transformed and quantized. During decoding, motion-compensated prediction and decoded residuals are combined to reconstruct the P-frame.

### 4. Entropy Coding

The quantized coefficients and motion vectors are serialized into a compact custom binary structure. The complete stream is then compressed losslessly using `bz2` and saved as a `.bin` file. The decoder reverses this process by decompressing and unpacking the stored arrays.

### 5. Evaluation and Visualization

The project also includes evaluation and visualization tools. It computes the compression ratio and frame-type breakdown, and it can optionally compute PSNR when reference frames are provided. A matplotlib-based figure shows the main codec stages, including color channels, DCT and quantization on one block, motion vectors, residual behavior, and reconstructed frames.

## b. Design Choices & Justification

### YCbCr Color Representation

YCbCr was selected because luminance and chrominance are handled separately. This makes chroma reduction possible and matches the design of common image and video compression systems.

### 4:2:0 Chroma Subsampling

The use of 4:2:0 subsampling reduces data size before transform coding. This is a standard multimedia design choice because the eye is less sensitive to chroma detail than to luminance detail.

### 8x8 DCT Blocks

The DCT is effective at concentrating energy into a small number of low-frequency coefficients. Using 8x8 blocks keeps the implementation simple and aligns well with common JPEG and MPEG teaching examples.

### JPEG-style Quantization Tables

The quantization tables preserve important low-frequency content while more aggressively reducing high-frequency detail. Scaling the tables with a quality factor makes it easy to study the trade-off between quality and compression.

### GOP Structure

The project uses a group-of-pictures structure where every `G`-th frame is an I-frame and the others are P-frames. This allows the codec to exploit temporal redundancy while still periodically resetting prediction drift.

### Three-Step Motion Search

Three-step search was chosen as a good compromise between simplicity, speed, and educational value. It is easier to explain and much cheaper than exhaustive block matching while still producing usable motion vectors.

### Residual Coding

Instead of storing full P-frames, the codec stores only the difference between the current content and its prediction. This is the central idea behind temporal compression and greatly reduces redundancy.

### Custom Bitstream With Lossless Compression

The project packs arrays manually with structural metadata and then applies `bz2` compression. This keeps the format understandable and portable while still satisfying the lossless compression requirement from the assignment.

## c. Experimental Analysis

The assignment asks for analysis of compression ratio versus quantization factor and for a demonstration of the effect of GOP size on compression. This project provides those experiments through the sweep command:

```bash
python run.py sweep sample_frames -o experiments.png
```

### Compression Ratio vs Quantization Factor

As the quality setting decreases, quantization becomes stronger and more transform coefficients become zero. This usually improves compression ratio because the serialized coefficient stream becomes easier to compress. The trade-off is that reconstruction quality decreases.

In practice, the curve usually shows a useful middle range where compression improves significantly without destroying visual quality. This makes the quality factor one of the most important codec parameters.

### Effect of GOP Size on Compression

When `GOP=1`, every frame is coded as an I-frame, so no temporal redundancy is exploited. This gives the weakest compression performance.

As GOP size increases, more frames are encoded as P-frames and the codec benefits more from motion-based prediction. Compression ratio therefore improves. However, if the GOP becomes too large, prediction errors may accumulate between intra refresh points.

### Additional Observation

The project also computes frame-type breakdown and can report PSNR when the original frames are available. Although PSNR is not explicitly required by the assignment brief, it provides a useful extra indicator of reconstruction fidelity.

## Reproducibility

```bash
python gen_test_frames.py -o sample_frames -n 12
python run.py encode sample_frames -o video.bin --gop 8 --q 50
python run.py decode video.bin -o decoded --ref sample_frames
python run.py viz sample_frames video.bin -o pipeline.png
python run.py sweep sample_frames -o experiments.png
```
