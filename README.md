<!-- PAI-SG-LINKS:BEGIN -->
## Project Links

- [Project Portal](https://statera-library.github.io/#repo-01_vol_20_convolutional_neural_networks)
- [Statera Library Portal](https://statera-library.github.io/)
<!-- PAI-SG-LINKS:END -->

# Volume 20 — Convolutional Neural Networks

> **Repository Status: Manuscript Upload in Progress**  
> The manuscript and technical materials for this repository are currently being prepared and uploaded. Please check back for updates.

## About This Volume

**Convolutional Neural Networks** connects the foundations of computer vision with the design and deployment of modern CNNs. Images contain spatial structure that general-purpose networks use inefficiently, and convolution offers a direct way to exploit it. This volume explains that idea from first principles and follows it through to operating vision systems.

The chapters begin with convolution and classical feature engineering, then move through CNN fundamentals, landmark architectures, modern backbones, training, and transfer learning. Classification, detection, and segmentation are followed by interpretability, edge optimization, production systems, and case studies. Many sections include code for hands-on study.

**Chapter 01 — Convolution and Pooling.** This chapter explains why images call for specialized networks. It covers image tensors, convolution, kernels, stride, and padding, and implements convolution from scratch. Pooling, receptive fields, feature maps, and channels then show how local patterns become wider visual context.

**Chapter 02 — Classic Computer Vision and Handcrafted Features.** Before networks learned features, engineers designed them. This chapter covers color spaces, edge and gradient operators, HOG, Haar features, LBP, and texture statistics. Gabor filters, wavelets, frequency analysis, image pyramids, SIFT, and ORB give readers tools that remain useful today.

**Chapter 03 — Classical Representations and Modern Integration.** This chapter links classical representations to learned ones. It examines PCA, ICA, sparse coding, bag of visual words, Fisher vectors, and random features, then extends image channels to thermal, depth, hyperspectral, and radar data. Comparisons and hybrid pipelines clarify when handcrafted features still add value.

**Chapter 04 — CNN Fundamentals.** Here the basic operations become a complete network. The chapter studies convolution, activation, and pooling blocks, compares convolutional with fully connected layers, and explains locality and parameter sharing. Forward passes, backpropagation, and introductory visualization reveal how a CNN computes and learns.

**Chapter 05 — Classic CNN Architectures.** This chapter follows the ideas that shaped the field through LeNet, AlexNet, VGGNet, GoogLeNet, ResNet, DenseNet, SqueezeNet, and MobileNet v1. Readers learn which problem each design addressed and how depth, connectivity, and efficiency evolved together.

**Chapter 06 — Modern Backbones.** Contemporary backbones balance accuracy, scale, and cost. This chapter examines the EfficientNet family, MobileNet v2 and v3, ResNeXt, WideResNet, RegNet, ConvNeXt, and NFNet. A comparison with Vision Transformers helps readers select a backbone by requirement rather than reputation.

**Chapter 07 — Training Strategies.** This chapter builds a reliable CNN training workflow, from dataset structure and data loading to augmentation with Mixup and CutMix. Loss functions, optimizers, learning rate schedules, regularization, mixed precision, and checkpointing are treated as coordinated choices that determine final quality.

**Chapter 08 — Transfer Learning in Computer Vision.** Pretrained models can reduce the data and compute a project needs. This chapter explains why transfer works and applies feature extraction, fine-tuning, layer freezing, and classifier head replacement. Domain adaptation and small-dataset strategies address cases where the target images differ or are scarce.

**Chapter 09 — CNNs for Image Classification.** Classification provides a clear setting for complete experiments. Readers progress from a CIFAR-10 baseline to CIFAR-100 and ImageNet-style training, then handle multi-class, multi-label, and imbalanced problems. Evaluation and error analysis show what a single accuracy figure leaves out.

**Chapter 10 — CNNs for Object Detection.** This chapter adds location to recognition. It explains backbone, neck, and head structures, the R-CNN family, SSD, RetinaNet, and YOLO, and contrasts CNN detectors with DETR. IoU and mAP calculations and a custom dataset workflow connect detector design to measurable results.

**Chapter 11 — CNNs for Segmentation.** Segmentation assigns meaning at the pixel level. This chapter studies FCN, U-Net, SegNet, and DeepLab, along with instance and panoptic tasks. Specialized losses, mIoU, Dice, and pixel accuracy lead to an industrial defect example in which boundaries and small regions matter.

**Chapter 12 — CNN Interpretability and Visualization.** Understanding a prediction is often as important as making it. This chapter applies filter and feature map visualization, saliency maps, Grad-CAM, and occlusion sensitivity. Embedding plots with t-SNE and UMAP and error case visualization help engineers find misleading cues and weak data.

**Chapter 13 — Efficient and Edge CNNs.** This chapter prepares models for limited hardware. It measures parameters, FLOPs, model size, and latency, then applies depthwise separable convolution, pruning, and INT8 and FP16 quantization. ONNX and TensorRT workflows and an edge deployment case connect compression to practical execution.

**Chapter 14 — CNNs in Real-World Systems.** A model is one part of a vision system. This chapter covers system architecture, data collection, labeling, production pipelines, validation, deployment, and inference. Drift monitoring, retraining, and case studies in robotics and manufacturing inspection show what sustained operation requires.

**Chapter 15 — Advanced CNN Topics.** This chapter broadens the design space with dilated and deformable convolutions, attention, and CNN-RNN hybrids. It extends CNNs to video and volumetric data, introduces self-supervised learning and neural architecture search, and considers applications beyond images.

**Chapter 16 — End-to-End Case Studies.** Complete projects bring the methods together. The cases include image classification, custom dataset training, transfer learning, defect detection, food inspection, and robotics vision. Readers practice connecting data, model, and evaluation decisions within one coherent workflow.

**Chapter 17 — Checklists and Best Practices.** The final chapter provides checklists for project start, dataset quality, architecture selection, training problems, evaluation, deployment, and production readiness. They help teams review assumptions early and confirm that evidence is complete before release.

Across these topics, the central principle is that **a vision system is only as sound as its weakest stage**. Data, architecture, training, evaluation, and hardware constraints must be considered together. Classical methods also remain relevant, offering interpretable tools when data is limited or the physics of a sensor is well understood.

For **Physical AI**, CNNs help machines interpret the environments in which they act. Useful perception must meet latency and power limits while coping with changing light, motion, and sensor noise. The **Physical AI Spider Grid (PAI-SG)** provides an architectural context for placing vision models across edge devices, on-premise systems, and cloud infrastructure while keeping safety responsibilities explicit.

---

## Chapter Directory

- [Chapter 01 — Convolution and Pooling](Chapter_01_Convolution_and_Pooling/)
- [Chapter 02 — Classic Computer Vision and Handcrafted Features](Chapter_02_Classic_Computer_Vision_and_Handcrafted_Features/)
- [Chapter 03 — Classical Representations and Modern Integration](Chapter_03_Classical_Representations_and_Modern_Integration/)
- [Chapter 04 — CNN Fundamentals](Chapter_04_CNN_Fundamentals/)
- [Chapter 05 — Classic CNN Architectures](Chapter_05_Classic_CNN_Architectures/)
- [Chapter 06 — Modern Backbones](Chapter_06_Modern_Backbones/)
- [Chapter 07 — Training Strategies](Chapter_07_Training_Strategies/)
- [Chapter 08 — Transfer Learning in Computer Vision](Chapter_08_Transfer_Learning_in_CV/)
- [Chapter 09 — CNNs for Image Classification](Chapter_09_CNNs_for_Image_Classification/)
- [Chapter 10 — CNNs for Object Detection](Chapter_10_CNNs_for_Object_Detection/)
- [Chapter 11 — CNNs for Segmentation](Chapter_11_CNNs_for_Segmentation/)
- [Chapter 12 — CNN Interpretability and Visualization](Chapter_12_CNN_Interpretability_and_Visualization/)
- [Chapter 13 — Efficient and Edge CNNs](Chapter_13_Efficient_and_Edge_CNNs/)
- [Chapter 14 — CNNs in Real-World Systems](Chapter_14_CNNs_in_Real_World_Systems/)
- [Chapter 15 — Advanced CNN Topics](Chapter_15_Advanced_CNN_Topics/)
- [Chapter 16 — End-to-End Case Studies](Chapter_16_End_to_End_Case_Studies/)
- [Chapter 17 — Checklists and Best Practices](Chapter_17_Checklists_and_Best_Practices/)

---

# Statera Working Group — Physical AI Knowledge Initiative

## About This Working Group

The **Statera Working Group** is an open technical knowledge initiative supporting research, engineering education, and responsible collaboration across artificial intelligence, robotics, autonomous systems, and Physical AI. Its repositories organize manuscripts, conceptual architectures, and technical studies to make foundational ideas accessible and encourage reproducible discussion. Educational examples and proposed architectures should not be understood as certified products or validated deployments unless the necessary supporting evidence is provided.

---

## Physical AI Spider Grid (PAI-SG)

![Physical AI Spider Grid](assets/Spider_Grid.png)

The **Physical AI Spider Grid (PAI-SG)** describes a conceptual framework linking robot-local **Edge AI**, facility-level **On-Premise AI**, and distributed **Cloud AI** capabilities. Learning and evaluation workflows may span these layers, while immediate control, safety supervision, data governance, and operational responsibilities must remain clearly assigned. The framework is intended to support an integrated view of sensing, representations, learning, planning, deployment, and continuous improvement.

---

## Global Collaboration

Researchers, practitioners, universities, and industrial teams are welcome to contribute technical corrections, reproducible experiments, educational material, and thoughtful comparisons of learning methods. Contributions should respect data provenance, intellectual property, applicable licenses, privacy, and safety requirements. Public repositories should contain only material approved for release.

---

## Research, Contribution, and Donation

This repository supports open technical discussion and responsible knowledge sharing. Collaboration and voluntary support do not imply endorsement, certification, or verification of any reported result. Performance claims should include their evaluation protocol, data conditions, compute budget, and known limitations.

---

## Contact

**Richard Minsoo Go**  
Statera Working Group

**Research Contact:** [gominsoo888@gmail.com](mailto:gominsoo888@gmail.com)  
**LinkedIn:** [Richard Minsoo Go](https://www.linkedin.com/in/richard-minsoo-go-a014b3312/)

---

**Physical AI Spider Grid (PAI-SG)**  
*Connecting Physical Intelligence — From Edge to Collective Intelligence — For a Smarter Real World*

**Many Robots · One Intelligence · A Smarter Tomorrow**
