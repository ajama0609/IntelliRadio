# Intelligent Channel Estimation

## Motivation  
Wireless channels in real-world environments are affected by complex factors such as multipath fading (e.g., Rayleigh NLoS scattering) and noise (AWGN). These impairments make accurate channel estimation challenging, especially for standard linear equalizers. To address this, I explored using deep learning—specifically an LSTM network—to capture and learn the temporal dynamics and distortions introduced by the channel.

The dataset is synthetically generated via GNU Radio, simulating a BPSK signal transmitted over a Rayleigh fading channel with additive white Gaussian noise. Importantly, the data is unprocessed raw complex samples directly from GNU Radio, which introduces additional difficulty since features like RMS normalization or power scaling per timestep are not applied yet. Incorporating such preprocessing could improve the model's robustness.

## Methodology  
The signal flow is as follows:  
**Byte Signal Source → BPSK Modulator → Rayleigh Fading + AWGN Channel → Linear Equalizer + LSTM Neural Network → Receiver**

The LSTM model is trained offline on the synthetic dataset to learn channel effects and equalize the received signal intelligently. The trained model weights are saved in `.npz` format, targeting real-time inference integration with GNU Radio or SDR hardware in the future.

## LSTM Model  
The LSTM model consists of 3 layers with a hidden size of 32 units, using bidirectional LSTM cells. The input features are the in-phase and quadrature components of the complex baseband signal, and the output predicts the equalized complex signal (real and imaginary parts). Batch normalization is applied between the LSTM and fully connected layers to improve training stability. The model is trained using Mean Squared Error (MSE) loss.

## Results  
The model demonstrates decreasing training loss over 30 epochs, starting around 1.0045 and reaching below 1.0001, indicating that the LSTM is learning to approximate the channel equalization task. Future work involves evaluating on real-world data and comparing with traditional equalizers quantitatively.

## Conclusion and Future Work  
This approach shows promise in handling complex wireless channel distortions using deep learning. Future improvements include:  
- Adding preprocessing such as RMS normalization to increase robustness.  
- Deploying and testing on real SDR hardware (e.g., HACRF) for live inference.  
- Exploring more advanced architectures or hybrid equalization methods.
