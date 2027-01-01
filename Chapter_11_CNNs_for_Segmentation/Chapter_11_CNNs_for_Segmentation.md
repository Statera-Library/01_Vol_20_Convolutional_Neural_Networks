**Volume 20. Convolutional Neural Networks**


# 11. CNNs for Segmentation

## 11.00 Segmentation Problem Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Image segmentation is a fundamental computer vision task that divides an image into meaningful regions by assigning labels to individual pixels. Unlike image classification, which identifies the overall category of an image, segmentation determines the spatial distribution of objects, structures, and background regions. This capability enables artificial intelligence systems to understand not only what is present but also its precise location, shape, and spatial extent.

Image segmentation represents a transition from image-level recognition to dense spatial prediction. Image classification typically produces a vector of category probabilities, while object detection generates bounding boxes and corresponding class labels. Segmentation produces pixel-level masks that describe object boundaries and internal regions more precisely. This additional spatial information is essential when rectangular bounding boxes cannot adequately represent irregular or complex shapes.

From a mathematical perspective, segmentation can be formulated as a mapping between an input image tensor and a spatial label map. An RGB image generally contains three channels representing red, green, and blue intensity values. For semantic segmentation, a convolutional neural network transforms this input into a spatial tensor containing class scores for each pixel. These scores are subsequently converted into probabilities and discrete class assignments.

Binary segmentation represents the simplest form of image segmentation, in which pixels are assigned to one of two categories, such as foreground and background. A binary segmentation model commonly generates a single output channel and applies a sigmoid activation function to estimate foreground probabilities. A predefined decision threshold converts these probabilities into a binary mask. Typical applications include surface defect identification, document extraction, and medical region delineation.

Semantic segmentation extends binary segmentation by assigning each pixel to one of several predefined semantic categories. For example, an autonomous driving system may classify pixels as roads, sidewalks, vehicles, pedestrians, buildings, or vegetation. All pixels belonging to the same semantic category receive the same class label, regardless of individual object identity. Semantic segmentation therefore provides comprehensive scene understanding without explicitly distinguishing separate objects of the same category.

Instance segmentation addresses the limitations of semantic segmentation by identifying individual object instances and generating a separate mask for each detected object. When multiple vehicles appear in an image, instance segmentation distinguishes their individual boundaries even when they belong to the same category. This capability is particularly valuable in robotic manipulation, automated object counting, warehouse automation, and industrial systems involving overlapping products.

Panoptic segmentation integrates semantic segmentation and instance segmentation into a unified representation of the visual environment. It distinguishes countable objects, commonly referred to as things, while simultaneously labeling continuous regions, commonly referred to as stuff. Vehicles and pedestrians are examples of things, whereas roads and vegetation are examples of stuff. The resulting representation provides both individual object identity and comprehensive pixel-level scene interpretation.

Traditional image segmentation techniques relied on handcrafted features, intensity thresholding, edge detection, region growing, clustering, and morphological operations. These methods remain effective when visual characteristics are predictable and environmental conditions are controlled. However, variations in illumination, texture, object appearance, and background complexity can reduce their reliability. CNN-based segmentation addresses many of these limitations through hierarchical feature learning from annotated training data.

Convolutional neural networks are particularly suitable for segmentation because they preserve spatial relationships through localized receptive fields and shared convolutional parameters. Early convolutional layers extract edges, textures, and local intensity patterns, while deeper layers capture increasingly abstract semantic information. Combining these representations allows segmentation networks to recognize complex objects while maintaining the spatial information required for accurate boundary prediction.

A major architectural challenge in CNN-based segmentation is balancing semantic abstraction with spatial resolution. Conventional classification networks progressively reduce feature map dimensions through pooling and strided convolution. Although this process increases the effective receptive field and reduces computational complexity, it can eliminate fine spatial details. Segmentation architectures must therefore recover or preserve spatial information while retaining the contextual understanding provided by deeper network layers.

Fully Convolutional Networks, commonly known as FCNs, introduced an important architectural foundation for modern CNN-based segmentation. By replacing conventional fully connected classification layers with convolutional prediction layers, FCNs generate spatial class score maps rather than a single image-level prediction. Upsampling operations restore the spatial dimensions of these maps, while skip connections can incorporate finer information from earlier convolutional stages.

Encoder-decoder architectures further improve segmentation by separating feature extraction from spatial reconstruction. The encoder progressively transforms the input image into compact semantic representations, while the decoder reconstructs higher-resolution prediction maps. U-Net is a representative architecture that connects corresponding encoder and decoder stages through skip connections. These connections preserve localization information and support accurate segmentation of small structures and irregular boundaries.

Other influential segmentation architectures include SegNet and the DeepLab family. SegNet reconstructs spatial feature maps using pooling indices retained during the encoding process. DeepLab employs dilated convolution to enlarge the receptive field without requiring equivalent reductions in spatial resolution. Later DeepLab architectures incorporate atrous spatial pyramid pooling to capture contextual information at multiple scales, improving recognition of objects with substantially different sizes.

Segmentation training requires carefully prepared datasets containing input images and corresponding ground truth masks. Each mask must accurately represent the spatial extent and category of relevant regions. Annotation formats may include pixel-level class maps, binary masks, polygons, and run-length encoding. Geometric data augmentation must be applied consistently to both images and masks, while categorical masks generally require nearest-neighbor interpolation to preserve valid class identifiers.

Loss functions play a central role in optimizing segmentation networks because training involves both pixel-level classification and spatial region agreement. Binary cross-entropy and categorical cross-entropy are commonly used for binary and multiclass semantic segmentation, respectively. Dice loss, focal loss, and combined objective functions can improve learning under class imbalance, particularly when important foreground regions occupy only a small proportion of the image.

Segmentation performance is evaluated using metrics that quantify classification correctness and spatial overlap. Pixel accuracy measures the proportion of correctly classified pixels, while Intersection over Union measures the overlap between predicted and ground truth regions relative to their combined area. Mean Intersection over Union averages class-specific IoU values, and the Dice coefficient provides another widely used measure of region similarity. Metric selection should reflect application requirements.

Industrial defect segmentation demonstrates the practical importance of pixel-level visual understanding. Manufacturing defects such as scratches, cracks, contamination, corrosion, and coating irregularities frequently exhibit irregular shapes that cannot be accurately represented by bounding boxes. Segmentation masks enable systems to estimate defect area, length, shape, and distribution. These measurements can support quality assessment, automated rejection decisions, and manufacturing process optimization.

In robotics and Physical AI systems, segmentation provides structured environmental information for perception, planning, and control. A mobile robot can identify traversable surfaces, obstacles, and restricted regions, while a robotic manipulator can use instance masks to isolate candidate objects. When combined with calibrated depth measurements, segmentation can support three-dimensional object localization, geometric reconstruction, grasp planning, and collision avoidance.

Practical segmentation deployment requires balancing prediction accuracy, spatial resolution, inference latency, memory consumption, and computational efficiency. High-resolution images can improve small-object and boundary recognition but substantially increase processing requirements. Lightweight CNN backbones, mixed-precision inference, quantization, and optimized decoding operations can improve deployment efficiency. The appropriate architecture depends on the operational environment and the consequences of segmentation errors.

Image segmentation ultimately transforms raw visual observations into structured spatial representations that support intelligent decision-making. Understanding its problem formulation establishes the foundation for studying FCN, U-Net, SegNet, DeepLab, instance segmentation, and panoptic segmentation. Together with appropriate loss functions, evaluation metrics, and industrial implementation strategies, these architectures form a comprehensive framework for developing reliable CNN-based spatial perception systems.

이미지 분할(Image Segmentation)은 이미지의 각 픽셀에 의미 있는 영역을 나타내는 레이블을 할당하여 이미지를 여러 영역으로 구분하는 핵심 컴퓨터 비전(Computer Vision) 작업이다. 이미지 분류(Image Classification)가 이미지 전체의 범주를 식별하는 작업이라면, 이미지 분할은 객체, 구조 및 배경 영역이 이미지 내에서 공간적으로 어떻게 분포하는지를 파악한다. 이러한 기능을 통해 인공지능 시스템은 이미지에 무엇이 존재하는지뿐만 아니라 해당 객체의 정확한 위치, 형태 및 공간적 범위까지 이해할 수 있다.

이미지 분할은 이미지 수준의 인식(Image-level Recognition)에서 조밀한 공간 예측(Dense Spatial Prediction)으로 전환되는 과정을 나타낸다. 이미지 분류는 일반적으로 범주별 확률 벡터를 생성하는 반면, 객체 탐지(Object Detection)는 경계 상자(Bounding Box)와 해당 클래스 레이블을 생성한다. 반면 이미지 분할은 객체의 경계를 더욱 정밀하게 표현하는 픽셀 수준의 마스크(Pixel-level Mask)를 생성한다. 이러한 추가적인 공간 정보는 직사각형 형태의 경계 상자만으로 복잡하거나 불규칙한 객체의 형태를 충분히 표현할 수 없는 상황에서 필수적이다.

수학적 관점에서 이미지 분할은 입력 이미지 텐서(Input Image Tensor)를 공간 레이블 맵(Spatial Label Map)으로 변환하는 매핑 함수로 정의할 수 있다. RGB 이미지는 일반적으로 빨강(Red), 초록(Green), 파랑(Blue)의 강도 값을 나타내는 세 개의 채널로 구성된다. 시맨틱 분할(Semantic Segmentation)을 위한 합성곱 신경망(Convolutional Neural Network, CNN)은 이러한 입력을 변환하여 각 픽셀에 대한 클래스 점수(Class Score)를 포함하는 공간 텐서를 생성한다. 이후 이 점수는 확률로 변환되고, 개별 픽셀에 대한 이산적인 클래스 할당에 사용된다.

이진 분할(Binary Segmentation)은 이미지 분할의 가장 단순한 형태로, 픽셀을 전경(Foreground)과 배경(Background)처럼 두 가지 범주 중 하나로 분류한다. 이진 분할 모델은 일반적으로 하나의 출력 채널을 생성하고 시그모이드 활성화 함수(Sigmoid Activation Function)를 적용하여 전경에 속할 확률을 추정한다. 미리 정의된 임계값(Threshold)을 사용하면 이러한 확률을 이진 마스크(Binary Mask)로 변환할 수 있다. 대표적인 응용 분야로는 표면 결함 식별, 문서 영역 추출 및 의료 영상의 특정 영역 분할이 있다.

시맨틱 분할(Semantic Segmentation)은 이진 분할을 확장하여 여러 개의 사전 정의된 의미 범주를 각 픽셀에 할당한다. 예를 들어 자율주행 시스템은 픽셀을 도로, 보도, 차량, 보행자, 건물 또는 식생과 같은 범주로 분류할 수 있다. 동일한 의미 범주에 속하는 모든 픽셀은 개별 객체의 정체와 관계없이 동일한 클래스 레이블을 부여받는다. 따라서 시맨틱 분할은 동일한 범주에 속하는 개별 객체를 구분하지 않으면서도 장면 전체에 대한 포괄적인 이해를 제공한다.

인스턴스 분할(Instance Segmentation)은 시맨틱 분할의 한계를 보완하기 위해 개별 객체 인스턴스를 식별하고 각각에 대해 별도의 마스크를 생성한다. 하나의 이미지에 여러 대의 차량이 나타나는 경우 인스턴스 분할은 동일한 범주에 속하더라도 각 차량의 개별 경계를 구분한다. 이러한 기능은 로봇 조작(Robotic Manipulation), 자동 객체 계수, 창고 자동화 및 서로 겹쳐 있는 제품을 처리하는 산업 시스템에서 특히 유용하다.

파놉틱 분할(Panoptic Segmentation)은 시맨틱 분할과 인스턴스 분할을 통합하여 시각 환경을 하나의 일관된 표현으로 구성한다. 이 방식은 일반적으로 개별 객체를 구분할 수 있는 사물(Things)과 연속적인 영역을 나타내는 배경 요소(Stuff)를 구분한다. 차량과 보행자는 사물의 예이며, 도로와 식생은 배경 요소의 예이다. 이를 통해 개별 객체의 정체성과 장면 전체의 픽셀 수준 해석을 동시에 제공할 수 있다.

전통적인 이미지 분할 기법은 수작업으로 설계한 특징(Handcrafted Features), 명암 임계값 처리(Intensity Thresholding), 에지 검출(Edge Detection), 영역 확장(Region Growing), 군집화(Clustering) 및 형태학적 연산(Morphological Operations)에 의존했다. 이러한 방법은 시각적 특성이 예측 가능하고 환경 조건이 통제된 상황에서 여전히 효과적이다. 그러나 조명, 질감, 객체 외형 및 배경 복잡성이 달라지면 신뢰성이 저하될 수 있다. CNN 기반 분할은 학습 데이터로부터 계층적인 특징을 학습함으로써 이러한 한계의 상당 부분을 해결한다.

합성곱 신경망은 국소 수용 영역(Local Receptive Field)과 공유 합성곱 파라미터(Shared Convolutional Parameters)를 통해 공간적 관계를 유지하므로 이미지 분할에 적합하다. 초기 합성곱 계층은 에지, 질감 및 국소적인 명암 패턴을 추출하며, 더 깊은 계층은 점차 추상화된 의미 정보를 학습한다. 이러한 표현을 결합하면 분할 네트워크는 복잡한 객체를 인식하면서도 정확한 경계 예측에 필요한 공간 정보를 유지할 수 있다.

CNN 기반 이미지 분할의 주요 아키텍처 과제는 의미적 추상화(Semantic Abstraction)와 공간 해상도(Spatial Resolution) 사이의 균형을 유지하는 것이다. 기존의 이미지 분류 네트워크는 풀링(Pooling)과 스트라이드 합성곱(Strided Convolution)을 통해 특징 맵(Feature Map)의 크기를 점진적으로 줄인다. 이러한 과정은 유효 수용 영역(Effective Receptive Field)을 확대하고 계산 복잡도를 낮추지만, 세밀한 공간 정보를 손실시킬 수 있다. 따라서 이미지 분할 아키텍처는 깊은 신경망 계층이 제공하는 문맥적 이해를 유지하면서 공간 정보를 복원하거나 보존해야 한다.

완전 합성곱 네트워크(Fully Convolutional Networks, FCNs)는 현대적인 CNN 기반 이미지 분할을 위한 중요한 아키텍처 기반을 마련했다. 기존의 완전 연결 분류 계층(Fully Connected Classification Layer)을 합성곱 예측 계층으로 대체함으로써 FCN은 이미지 전체에 대한 단일 예측값이 아니라 공간적인 클래스 점수 맵(Spatial Class Score Map)을 생성한다. 업샘플링(Upsampling) 연산은 이러한 맵의 공간적 크기를 복원하며, 스킵 연결(Skip Connection)은 초기 합성곱 단계에서 추출한 더 세밀한 정보를 통합하는 데 사용된다.

인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 특징 추출과 공간적 재구성 과정을 분리하여 이미지 분할 성능을 더욱 향상시킨다. 인코더(Encoder)는 입력 이미지를 점진적으로 압축된 의미 표현으로 변환하며, 디코더(Decoder)는 이를 다시 높은 해상도의 예측 맵으로 복원한다. U-Net은 대응하는 인코더와 디코더 단계 사이에 스킵 연결을 사용하는 대표적인 아키텍처이다. 이러한 연결은 위치 정보를 보존하고 작은 구조와 불규칙한 경계를 더욱 정확하게 분할할 수 있도록 지원한다.

이미지 분할 분야에 영향을 준 다른 주요 아키텍처로는 SegNet과 DeepLab 계열이 있다. SegNet은 인코딩 과정에서 보존한 풀링 인덱스(Pooling Indices)를 사용하여 공간적인 특징 맵을 복원한다. DeepLab은 공간 해상도를 동일한 수준으로 축소하지 않으면서 수용 영역을 확대하기 위해 확장 합성곱(Dilated Convolution)을 활용한다. 이후 발전한 DeepLab 아키텍처는 아트러스 공간 피라미드 풀링(Atrous Spatial Pyramid Pooling)을 도입하여 여러 스케일의 문맥 정보를 포착하고 크기가 크게 다른 객체에 대한 인식 성능을 향상시킨다.

이미지 분할 모델을 학습하려면 입력 이미지와 이에 대응하는 정답 마스크(Ground Truth Mask)가 포함된 데이터셋을 신중하게 준비해야 한다. 각 마스크는 관련 영역의 공간적 범위와 범주를 정확하게 표현해야 한다. 어노테이션 형식에는 픽셀 단위 클래스 맵(Pixel-level Class Map), 이진 마스크, 다각형(Polygon) 및 런 렝스 인코딩(Run-Length Encoding) 등이 포함될 수 있다. 기하학적 데이터 증강(Geometric Data Augmentation)은 이미지와 마스크에 동일하게 적용해야 하며, 범주형 마스크는 유효한 클래스 식별자를 보존하기 위해 일반적으로 최근접 이웃 보간(Nearest-Neighbor Interpolation)을 사용해야 한다.

손실 함수(Loss Function)는 이미지 분할 모델의 최적화에서 핵심적인 역할을 한다. 학습 과정에서 픽셀 수준의 분류 정확도와 공간 영역의 일치도를 함께 고려해야 하기 때문이다. 이진 교차 엔트로피(Binary Cross-Entropy)와 범주형 교차 엔트로피(Categorical Cross-Entropy)는 각각 이진 및 다중 클래스 시맨틱 분할에 일반적으로 사용된다. 클래스 불균형(Class Imbalance)이 존재하는 경우 Dice Loss, Focal Loss 및 여러 목적 함수를 결합한 손실 함수를 활용하면 학습 성능을 향상시킬 수 있다. 특히 중요한 전경 영역이 전체 이미지에서 매우 작은 비율만 차지하는 상황에서 이러한 방법이 유용하다.

이미지 분할 성능은 분류의 정확성과 공간적 중첩 정도를 정량화하는 지표를 사용하여 평가한다. 픽셀 정확도(Pixel Accuracy)는 올바르게 분류된 픽셀의 비율을 측정하며, 교집합 대비 합집합(Intersection over Union, IoU)은 예측 영역과 정답 영역의 교집합을 두 영역의 합집합으로 나눈 값을 측정한다. 평균 교집합 대비 합집합(Mean Intersection over Union, mIoU)은 클래스별 IoU 값을 평균하며, Dice 계수(Dice Coefficient) 역시 영역 유사도를 측정하는 데 널리 사용된다. 평가 지표는 실제 응용 분야의 요구사항을 반영하여 선택해야 한다.

산업용 결함 분할(Industrial Defect Segmentation)은 픽셀 수준의 시각적 이해가 실질적으로 얼마나 중요한지를 보여주는 대표적인 사례이다. 스크래치, 균열, 오염, 부식 및 코팅 불균일과 같은 제조 결함은 불규칙한 형태를 가지는 경우가 많아 경계 상자만으로 정확하게 표현하기 어렵다. 이미지 분할 마스크를 사용하면 결함의 면적, 길이, 형태 및 분포를 추정할 수 있다. 이러한 측정 결과는 품질 평가, 자동 불량품 판정 및 제조 공정 최적화를 지원할 수 있다.

로보틱스와 피지컬 AI(Physical AI) 시스템에서 이미지 분할은 인식, 계획 및 제어를 지원하는 구조화된 환경 정보를 제공한다. 이동 로봇은 주행 가능한 표면, 장애물 및 진입 제한 영역을 식별할 수 있으며, 로봇 매니퓰레이터(Robotic Manipulator)는 인스턴스 마스크를 사용하여 조작 대상이 되는 객체를 분리할 수 있다. 보정된 깊이 측정값(Calibrated Depth Measurement)과 결합하면 이미지 분할은 3차원 객체 위치 추정, 기하학적 재구성, 파지 계획(Grasp Planning) 및 충돌 회피(Collision Avoidance)를 지원할 수 있다.

실제 시스템에 이미지 분할 모델을 배포하려면 예측 정확도, 공간 해상도, 추론 지연 시간(Inference Latency), 메모리 사용량 및 계산 효율성 사이의 균형을 고려해야 한다. 고해상도 이미지는 작은 객체와 경계를 더욱 정확하게 인식하는 데 도움이 되지만, 처리에 필요한 자원도 크게 증가시킨다. 경량 CNN 백본(Lightweight CNN Backbone), 혼합 정밀도 추론(Mixed-Precision Inference), 양자화(Quantization) 및 최적화된 디코딩 연산(Decoding Operation)을 활용하면 배포 효율성을 향상시킬 수 있다. 적절한 아키텍처는 실제 운영 환경과 분할 오류가 초래하는 결과에 따라 결정해야 한다.

이미지 분할은 궁극적으로 원시 시각 정보를 지능적인 의사결정을 지원하는 구조화된 공간 표현으로 변환한다. 이미지 분할의 문제 정의를 이해하는 것은 FCN, U-Net, SegNet, DeepLab, 인스턴스 분할 및 파놉틱 분할을 학습하기 위한 기초가 된다. 이러한 아키텍처는 적절한 손실 함수, 평가 지표 및 산업용 구현 전략과 결합되어 신뢰성 있는 CNN 기반 공간 인식 시스템을 개발하기 위한 포괄적인 기술적 기반을 형성한다.

## 11.01 FCN

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

Fully Convolutional Networks (FCNs) represent a fundamental development in deep learning-based image segmentation. They extend conventional convolutional neural networks by replacing fully connected classification layers with convolutional operations, allowing the network to generate spatial predictions for every pixel in an input image. This architectural change enables CNNs to perform dense prediction while preserving the spatial structure required for image segmentation.

Traditional CNN architectures are primarily designed for image classification. They progressively transform an input image into feature maps with increasingly abstract representations and eventually convert these representations into a fixed-length feature vector. Fully connected layers then produce class probabilities for the entire image. Although this approach is effective for image-level recognition, it does not directly provide the spatial information needed to identify the precise location and boundaries of individual objects.

The central idea of FCN is to preserve spatial prediction throughout the network rather than collapsing the entire image into a single feature vector. By replacing fully connected layers with convolutional layers, an FCN can process images of different spatial dimensions and produce corresponding spatial output maps. Each output position represents a prediction associated with a particular image region, making the architecture suitable for pixel-level classification and semantic segmentation.

An FCN typically consists of a convolutional feature extraction backbone, a classification layer implemented through convolution, and an upsampling mechanism that restores spatial resolution. The backbone extracts hierarchical visual features from the input image. Deeper layers capture semantic information about objects and scene categories, while earlier layers retain more detailed spatial characteristics. The final prediction layer converts the extracted representations into class-specific score maps.

The feature extraction backbone can be based on established classification architectures such as VGGNet, AlexNet, or other convolutional networks. During the conversion process, the original classification network is modified to support dense prediction. Fully connected layers are transformed into convolutional equivalents, allowing their learned parameters to operate over spatial feature maps. This modification preserves much of the pretrained representation while enabling the network to generate spatially organized predictions.

A conventional convolutional backbone progressively reduces feature map resolution through pooling and strided convolution. For example, an input image may pass through several stages that reduce its spatial dimensions by factors of two. After multiple downsampling operations, the final feature map may have only a small fraction of the original image resolution. Although this process increases the receptive field and captures high-level semantic information, it also removes fine spatial details that are important for accurate object boundaries.

FCN addresses this resolution problem through upsampling operations that reconstruct higher-resolution prediction maps from lower-resolution feature representations. The network initially predicts class scores at a reduced spatial resolution and then expands these predictions to approximate the original image dimensions. This process transforms compact semantic representations into dense pixel-level outputs. The quality of segmentation depends significantly on how effectively the network restores spatial information during this reconstruction process.

Transposed convolution, sometimes called deconvolution, is one technique used for learnable upsampling in FCN architectures. Unlike ordinary convolution, which generally reduces or preserves spatial dimensions depending on its configuration, transposed convolution increases the spatial dimensions of its input feature maps. Its filters contain trainable parameters that allow the network to learn how low-resolution features should contribute to higher-resolution predictions. This enables the upsampling process to adapt to the characteristics of the training dataset.

Interpolation-based upsampling provides another approach to spatial reconstruction. Bilinear interpolation estimates new pixel values using weighted combinations of neighboring values, while nearest-neighbor interpolation selects the closest existing value. These operations do not introduce additional learnable parameters in their standard forms. Although interpolation is computationally efficient, it cannot independently recover spatial details that were completely lost during earlier downsampling operations.

The original FCN architecture introduced several variants that differ primarily in their upsampling strategies and use of intermediate feature maps. These variants are commonly identified as FCN-32s, FCN-16s, and FCN-8s. Their naming convention reflects the effective spatial reduction factor of the prediction before its final reconstruction. Understanding these variants provides an important foundation for understanding how multiscale feature integration improves segmentation accuracy.

FCN-32s represents the simplest of these three configurations. It generates class score maps from the deepest feature representation, which typically has a spatial resolution reduced by a factor of thirty-two relative to the input image. The resulting prediction is then upsampled by a factor of thirty-two to produce the final segmentation map. This architecture benefits from deep semantic features but has limited access to detailed spatial information. Consequently, object boundaries may appear coarse, and small structures may be difficult to distinguish.

FCN-16s improves spatial prediction by combining the final deep feature representation with an intermediate feature map from an earlier network stage. The deep representation is first upsampled to match the intermediate feature resolution, and the corresponding class score maps are combined. The fused representation is then upsampled again to recover the original image dimensions. This process introduces additional localization information while retaining the semantic understanding provided by deeper layers.

FCN-8s extends this approach by incorporating another intermediate feature representation with higher spatial resolution. It combines information from deep, intermediate, and relatively shallow feature stages before the final upsampling operation. These feature fusion steps progressively restore spatial details that would otherwise be lost. As a result, FCN-8s generally produces more accurate object boundaries and finer segmentation structures than FCN-32s and FCN-16s.

The use of intermediate feature maps is closely related to the concept of skip connections. In FCN, skip connections provide direct pathways through which spatial information from earlier network stages can contribute to the final prediction. Deep layers provide strong semantic understanding but have reduced spatial resolution, whereas shallow layers preserve local structures and boundary information. Combining these representations allows the network to balance semantic recognition and precise localization.

Feature fusion requires compatible spatial dimensions and channel representations. Before combining feature maps from different stages, their spatial resolutions must be aligned through appropriate upsampling operations. Class score maps can then be added element-wise when their dimensions and class channels match. This approach integrates predictions from multiple network depths without requiring a separate complex decoding architecture. The resulting segmentation maps benefit from both high-level context and lower-level localization information.

The mathematical formulation of FCN begins with an input image represented as a tensor containing spatial dimensions and color channels. The convolutional backbone transforms this tensor into hierarchical feature representations. A final convolutional prediction layer generates a score tensor in which each spatial position contains a score for every target class. A softmax operation converts these scores into class probabilities for multiclass segmentation, while an argmax operation selects the most probable class for each pixel.

For an image containing multiple semantic categories, the output score tensor can be represented with dimensions corresponding to the reduced height, reduced width, and number of classes. Upsampling expands the first two dimensions while preserving the class dimension. The final prediction therefore assigns a semantic category to each pixel in the reconstructed image. This formulation allows FCN to transform conventional classification backbones into fully spatial prediction systems.

Training an FCN requires images paired with pixel-level ground truth segmentation masks. Each mask represents the expected semantic category of every valid pixel. During training, the network produces class scores and compares them with the corresponding ground truth labels. Categorical cross-entropy is commonly used to measure the difference between predicted class distributions and target labels. The loss is calculated across valid pixels and propagated backward through the network to update its parameters.

The optimization process adjusts both feature extraction and prediction layers so that the network learns representations suitable for dense classification. Gradients propagate through the convolutional backbone, feature fusion operations, and learnable upsampling layers when transposed convolution is used. This end-to-end learning process allows the architecture to optimize semantic recognition and spatial reconstruction together. Training quality depends on annotation accuracy, class distribution, image diversity, and appropriate optimization settings.

Pretrained classification networks provide an effective starting point for FCN training. Their early and intermediate layers already contain useful representations of edges, textures, shapes, and object structures. Transferring these representations can reduce the amount of task-specific training data required and accelerate convergence. The newly introduced prediction layers and upsampling components can be initialized separately and trained together with the backbone. Fine-tuning allows the complete network to adapt to the target segmentation domain.

Data preparation is particularly important because FCN training requires accurate pixel-level annotations. Images and masks must have consistent dimensions, spatial alignment, and corresponding transformations. Random cropping, horizontal flipping, scaling, and other geometric augmentations can improve generalization when applied consistently to both images and masks. Interpolation methods must be selected carefully because ordinary bilinear interpolation can create invalid intermediate class identifiers when applied directly to categorical ground truth masks.

One important characteristic of FCN is its ability to accept variable-sized images, provided the network operations and implementation support the corresponding spatial dimensions. Unlike conventional fully connected classification architectures, convolutional prediction layers do not require a fixed-length flattened input representation. This flexibility makes FCN suitable for different image resolutions and segmentation environments. However, practical implementations may still impose input-size constraints because of memory capacity, computational requirements, or batching strategies.

FCN has several important advantages over conventional image classification networks. It produces dense spatial predictions through an end-to-end trainable architecture and can reuse pretrained convolutional backbones. Its fully convolutional design also supports efficient processing of spatially structured visual information. Furthermore, skip connections provide a relatively straightforward mechanism for combining semantic and localization information without introducing an entirely separate object proposal or region classification pipeline.

Despite these advantages, FCN also has limitations. Repeated downsampling can remove fine structures that cannot be completely recovered through upsampling. Although skip connections improve localization, they do not guarantee precise object boundaries in every situation. Small objects, thin structures, overlapping regions, and visually ambiguous boundaries remain challenging. The final segmentation quality also depends on the resolution of intermediate feature maps and the effectiveness of the selected feature fusion strategy.

Another limitation involves computational and memory requirements. High-resolution input images produce large intermediate feature maps, increasing GPU memory consumption during training and inference. The use of multiple feature fusion stages introduces additional computational operations and memory transfers. In real-time systems, these requirements must be considered together with inference latency, throughput, and hardware capabilities. Model optimization and input resolution selection are therefore important deployment decisions.

FCN established an important foundation for subsequent segmentation architectures, particularly encoder-decoder networks and multiscale feature fusion approaches. Its introduction demonstrated that convolutional networks could perform dense pixel-level prediction rather than only image-level classification. The architectural principles of convolutional prediction, learned upsampling, and skip connections influenced later models such as U-Net, SegNet, and DeepLab. These architectures extended the original FCN concepts to improve spatial reconstruction, contextual understanding, and boundary accuracy.

In industrial computer vision, FCN-based segmentation can be applied to identifying surface defects, separating products from backgrounds, and locating irregular regions in manufacturing images. A segmentation model can estimate the spatial extent of a scratch, crack, stain, or damaged surface rather than simply indicating that an image contains a defect. This information can support defect area measurement, quality grading, and automated inspection decisions. However, the suitability of FCN depends on the required boundary precision and the characteristics of the inspection environment.

In robotics and Physical AI applications, FCN provides a foundation for transforming camera observations into structured semantic maps. A mobile robot can use segmentation outputs to distinguish roads, obstacles, vegetation, and operational regions. A robotic manipulator can identify object surfaces and relevant spatial regions for subsequent manipulation tasks. When segmentation is combined with depth information, camera calibration, and geometric processing, the resulting perception pipeline can support three-dimensional scene interpretation and environment-aware decision-making.

The original contribution of FCN is therefore not limited to a particular network architecture. It established a general design principle in which convolutional neural networks preserve spatial representations and generate dense predictions through fully convolutional processing. Its variants demonstrated how combining feature maps from different network depths improves the balance between semantic understanding and spatial localization. These principles remain central to modern CNN-based segmentation systems and provide the conceptual foundation for understanding more advanced segmentation architectures.

완전 합성곱 네트워크(Fully Convolutional Networks, FCNs)는 딥러닝 기반 이미지 분할(Deep Learning-based Image Segmentation) 분야에서 중요한 발전을 이룬 기술이다. FCN은 기존 합성곱 신경망(Convolutional Neural Network, CNN)의 완전 연결 계층(Fully Connected Layer)을 합성곱 연산으로 대체하여, 입력 이미지의 모든 픽셀에 대한 공간적 예측을 생성할 수 있도록 확장한 구조이다. 이러한 아키텍처의 변화는 이미지의 공간 구조를 보존하면서 조밀한 예측(Dense Prediction)을 수행할 수 있게 하며, 이미지 분할에 필요한 픽셀 수준의 분류를 가능하게 한다.

기존 CNN 아키텍처는 주로 이미지 분류(Image Classification)를 목적으로 설계되었다. 입력 이미지를 여러 단계에 걸쳐 변환하면서 점점 더 추상적인 표현을 포함하는 특징 맵(Feature Map)을 생성하고, 최종적으로 이러한 표현을 고정 길이의 특징 벡터(Fixed-length Feature Vector)로 변환한다. 이후 완전 연결 계층이 이미지 전체에 대한 클래스 확률을 출력한다. 이러한 접근 방식은 이미지 수준의 인식에는 효과적이지만, 개별 객체의 정확한 위치와 경계를 식별하는 데 필요한 공간 정보를 직접 제공하지 못한다.

FCN의 핵심 개념은 이미지 전체를 하나의 특징 벡터로 압축하는 대신 네트워크 내부에서 공간적 예측을 유지하는 것이다. 완전 연결 계층을 합성곱 계층으로 대체하면 FCN은 서로 다른 공간적 크기를 가진 이미지를 처리하고 이에 대응하는 공간 출력 맵(Spatial Output Map)을 생성할 수 있다. 출력의 각 위치는 특정 이미지 영역에 대응하는 예측을 나타내므로, 이 아키텍처는 픽셀 수준의 분류와 시맨틱 분할(Semantic Segmentation)에 적합하다.

FCN은 일반적으로 합성곱 특징 추출 백본(Convolutional Feature Extraction Backbone), 합성곱 연산으로 구현된 분류 계층 및 공간 해상도를 복원하는 업샘플링(Upsampling) 메커니즘으로 구성된다. 백본은 입력 이미지로부터 계층적인 시각적 특징을 추출한다. 깊은 계층은 객체와 장면 범주에 대한 의미 정보를 포착하며, 초기 계층은 더욱 세밀한 공간적 특성을 유지한다. 최종 예측 계층은 추출된 표현을 클래스별 점수 맵(Class-specific Score Map)으로 변환한다.

특징 추출 백본은 VGGNet, AlexNet 또는 기타 합성곱 신경망과 같은 기존 분류 아키텍처를 기반으로 구성할 수 있다. FCN으로 변환하는 과정에서는 기존 분류 네트워크를 조밀한 예측에 적합하도록 수정한다. 완전 연결 계층을 합성곱 계층으로 변환하면 학습된 파라미터가 공간 특징 맵 전체에서 작동할 수 있다. 이러한 수정은 사전 학습된 표현(Pretrained Representation)의 상당 부분을 유지하면서 네트워크가 공간적으로 구성된 예측을 생성할 수 있도록 한다.

일반적인 합성곱 백본은 풀링(Pooling)과 스트라이드 합성곱(Strided Convolution)을 통해 특징 맵의 해상도를 점진적으로 감소시킨다. 예를 들어 입력 이미지는 여러 단계를 거치면서 공간적 크기가 각각 2배씩 감소할 수 있다. 여러 번의 다운샘플링(Downsampling) 연산을 거치면 최종 특징 맵은 원본 이미지 해상도의 일부에 불과한 작은 크기가 된다. 이러한 과정은 수용 영역(Receptive Field)을 확대하고 고수준의 의미 정보를 추출하는 데 효과적이지만, 정확한 객체 경계에 중요한 세밀한 공간 정보를 제거할 수도 있다.

FCN은 저해상도 특징 표현으로부터 고해상도 예측 맵을 재구성하는 업샘플링 연산을 통해 이러한 해상도 문제를 해결한다. 네트워크는 처음에 축소된 공간 해상도에서 클래스 점수 맵을 예측한 다음, 이를 확장하여 원본 이미지의 크기에 근접하도록 복원한다. 이러한 과정은 압축된 의미 표현을 조밀한 픽셀 수준의 출력으로 변환한다. 분할 결과의 품질은 이러한 재구성 과정에서 공간 정보를 얼마나 효과적으로 복원하는지에 크게 좌우된다.

전치 합성곱(Transposed Convolution)은 FCN 아키텍처에서 학습 가능한 업샘플링을 구현하는 대표적인 방법이다. 전치 합성곱은 때때로 디컨볼루션(Deconvolution)이라고도 불린다. 일반적인 합성곱이 설정에 따라 공간적 크기를 감소시키거나 유지하는 것과 달리, 전치 합성곱은 입력 특징 맵의 공간적 크기를 증가시킨다. 필터에는 학습 가능한 파라미터가 포함되어 있어 저해상도 특징이 고해상도 예측에 어떻게 기여해야 하는지를 네트워크가 학습할 수 있다. 이를 통해 업샘플링 과정이 학습 데이터의 특성에 적응할 수 있다.

보간법 기반 업샘플링(Interpolation-based Upsampling)은 공간 정보를 복원하는 또 다른 방법이다. 쌍선형 보간(Bilinear Interpolation)은 주변 값의 가중 조합을 사용하여 새로운 픽셀 값을 추정하며, 최근접 이웃 보간(Nearest-Neighbor Interpolation)은 가장 가까운 기존 값을 선택한다. 일반적인 형태의 이러한 연산은 추가적인 학습 가능 파라미터를 필요로 하지 않는다. 보간법은 계산 효율성이 높지만, 이전 다운샘플링 과정에서 완전히 손실된 공간적 세부 정보를 독립적으로 복구할 수는 없다.

초기 FCN 아키텍처는 주로 업샘플링 전략과 중간 특징 맵의 사용 방식에 따라 여러 가지 변형 구조를 제시했다. 이러한 구조는 일반적으로 FCN-32s, FCN-16s 및 FCN-8s로 구분된다. 명칭은 최종 복원 이전의 예측 맵이 원본 이미지에 비해 어느 정도 축소된 공간 해상도를 가지는지를 나타낸다. 이러한 변형 구조를 이해하는 것은 다중 스케일 특징 통합(Multiscale Feature Integration)이 분할 정확도를 어떻게 향상시키는지 이해하는 중요한 기초가 된다.

FCN-32s는 세 가지 구성 중 가장 단순한 구조이다. 가장 깊은 특징 표현으로부터 클래스 점수 맵을 생성하며, 이 특징 맵은 일반적으로 입력 이미지에 비해 공간 해상도가 32분의 1로 축소되어 있다. 생성된 예측 결과는 32배 업샘플링을 통해 최종 분할 맵으로 복원된다. 이 아키텍처는 깊은 계층의 의미적 특징을 활용할 수 있지만, 세밀한 공간 정보에 접근하는 능력은 제한적이다. 따라서 객체 경계가 거칠게 표현될 수 있으며 작은 구조를 구분하기 어려울 수 있다.

FCN-16s는 최종적인 깊은 특징 표현과 네트워크의 초기 단계에서 추출한 중간 특징 맵을 결합하여 공간적 예측을 개선한다. 먼저 깊은 특징 표현을 업샘플링하여 중간 특징 맵과 동일한 해상도로 맞춘 다음, 대응하는 클래스 점수 맵을 결합한다. 이후 융합된 표현을 다시 업샘플링하여 원본 이미지의 크기로 복원한다. 이러한 과정은 깊은 계층에서 제공하는 의미적 이해를 유지하면서 추가적인 위치 정보를 도입한다.

FCN-8s는 공간 해상도가 더 높은 또 다른 중간 특징 표현을 통합하여 이러한 접근 방식을 확장한다. 최종 업샘플링 연산을 수행하기 전에 깊은 특징 계층, 중간 특징 계층 및 상대적으로 얕은 특징 계층의 정보를 결합한다. 이러한 특징 융합 단계는 손실될 수 있는 공간적 세부 정보를 점진적으로 복원한다. 그 결과 FCN-8s는 일반적으로 FCN-32s와 FCN-16s보다 더욱 정확한 객체 경계와 세밀한 분할 구조를 생성한다.

중간 특징 맵의 사용은 스킵 연결(Skip Connection) 개념과 밀접하게 관련되어 있다. FCN에서 스킵 연결은 초기 네트워크 단계의 공간 정보가 최종 예측에 직접 기여할 수 있도록 경로를 제공한다. 깊은 계층은 강력한 의미적 이해를 제공하지만 공간 해상도가 낮아지는 반면, 얕은 계층은 국소적인 구조와 경계 정보를 보존한다. 이러한 표현을 결합하면 네트워크는 의미적 인식과 정확한 위치 추정 사이의 균형을 유지할 수 있다.

특징 융합(Feature Fusion)을 수행하려면 서로 다른 단계에서 추출한 특징 맵의 공간적 크기와 채널 표현이 서로 호환되어야 한다. 서로 다른 단계의 특징 맵을 결합하기 전에 적절한 업샘플링 연산을 통해 공간 해상도를 정렬해야 한다. 이후 차원과 클래스 채널이 일치하는 경우 클래스 점수 맵을 원소별 덧셈(Element-wise Addition) 방식으로 결합할 수 있다. 이러한 접근 방식은 별도의 복잡한 디코딩 아키텍처를 추가하지 않고도 여러 깊이의 네트워크 정보를 통합한다. 결과적으로 최종 분할 맵은 고수준의 문맥 정보와 저수준의 위치 정보를 모두 활용할 수 있다.

FCN의 수학적 표현은 공간적 차원과 색상 채널을 포함하는 텐서로 입력 이미지를 나타내는 것에서 시작한다. 합성곱 백본은 이 텐서를 계층적인 특징 표현으로 변환한다. 최종 합성곱 예측 계층은 각 공간 위치에 대상 클래스별 점수가 포함된 점수 텐서(Score Tensor)를 생성한다. 소프트맥스 연산(Softmax Operation)은 다중 클래스 분할에서 이러한 점수를 클래스 확률로 변환하며, 아그맥스 연산(Argmax Operation)은 각 픽셀에 대해 확률이 가장 높은 클래스를 선택한다.

여러 의미 범주를 포함하는 이미지의 경우 출력 점수 텐서는 축소된 높이, 축소된 너비 및 클래스 수에 해당하는 차원으로 표현할 수 있다. 업샘플링은 클래스 차원을 유지하면서 앞의 두 공간적 차원을 확장한다. 최종 예측 결과는 복원된 이미지의 각 픽셀에 의미 범주를 할당한다. 이러한 구조를 통해 FCN은 기존의 분류 백본을 완전한 공간 예측 시스템으로 변환할 수 있다.

FCN을 학습하려면 픽셀 수준의 정답 분할 마스크(Ground Truth Segmentation Mask)가 포함된 이미지 데이터가 필요하다. 각 마스크는 모든 유효 픽셀에 대해 기대되는 의미 범주를 나타낸다. 학습 과정에서 네트워크는 클래스 점수를 생성하고 이를 대응하는 정답 레이블과 비교한다. 범주형 교차 엔트로피(Categorical Cross-Entropy)는 예측된 클래스 분포와 목표 레이블 사이의 차이를 측정하는 데 일반적으로 사용된다. 손실은 유효한 픽셀 전체에 걸쳐 계산되며, 역전파를 통해 네트워크 파라미터를 갱신한다.

최적화 과정에서는 네트워크가 조밀한 분류에 적합한 표현을 학습하도록 특징 추출 계층과 예측 계층을 함께 조정한다. 전치 합성곱을 사용하여 학습 가능한 업샘플링을 구현하는 경우, 기울기는 합성곱 백본, 특징 융합 연산 및 업샘플링 계층을 통해 전파된다. 이러한 종단 간 학습(End-to-End Learning)을 통해 아키텍처는 의미적 인식과 공간적 재구성을 함께 최적화할 수 있다. 학습 품질은 어노테이션의 정확성, 클래스 분포, 이미지 다양성 및 적절한 최적화 설정에 영향을 받는다.

사전 학습된 분류 네트워크(Pretrained Classification Network)는 FCN 학습을 시작하기 위한 효과적인 기반을 제공한다. 초기 및 중간 계층은 이미 에지, 질감, 형태 및 객체 구조에 대한 유용한 표현을 학습하고 있다. 이러한 표현을 전이하면 작업별 학습에 필요한 데이터의 양을 줄이고 수렴 속도를 높일 수 있다. 새롭게 추가된 예측 계층과 업샘플링 구성 요소는 별도로 초기화한 다음 백본과 함께 학습할 수 있다. 미세 조정(Fine-tuning)을 통해 전체 네트워크가 대상 분할 도메인에 적응하게 된다.

FCN 학습에서는 픽셀 수준의 정확한 어노테이션이 필요하므로 데이터 준비가 특히 중요하다. 이미지와 마스크는 동일한 크기, 공간적 정렬 및 대응하는 변환을 유지해야 한다. 랜덤 크롭(Random Cropping), 수평 반전(Horizontal Flipping), 스케일 조정(Scaling) 및 기타 기하학적 데이터 증강을 이미지와 마스크에 일관되게 적용하면 일반화 성능을 향상시킬 수 있다. 보간 방법도 신중하게 선택해야 한다. 범주형 정답 마스크에 일반적인 쌍선형 보간을 직접 적용하면 유효하지 않은 중간 클래스 식별자가 생성될 수 있기 때문이다.

FCN의 중요한 특징 중 하나는 네트워크 연산과 구현이 해당 공간적 크기를 지원하는 경우 서로 다른 크기의 이미지를 입력으로 받을 수 있다는 점이다. 기존의 완전 연결 기반 분류 아키텍처와 달리 합성곱 예측 계층은 고정 길이로 평탄화된 입력 표현을 요구하지 않는다. 이러한 유연성은 FCN을 다양한 이미지 해상도와 분할 환경에 적합하게 만든다. 그러나 실제 구현에서는 메모리 용량, 계산 요구사항 또는 배치 처리 전략으로 인해 여전히 입력 크기에 제약이 발생할 수 있다.

FCN은 기존 이미지 분류 네트워크와 비교했을 때 몇 가지 중요한 장점을 가진다. 종단 간 학습이 가능한 아키텍처를 통해 조밀한 공간 예측을 생성하며, 사전 학습된 합성곱 백본을 재사용할 수 있다. 완전 합성곱 구조는 공간적으로 구성된 시각 정보도 효율적으로 처리할 수 있다. 또한 스킵 연결은 별도의 객체 후보 영역 생성이나 영역 분류 파이프라인을 구축하지 않고도 의미 정보와 위치 정보를 결합할 수 있는 비교적 간단한 방법을 제공한다.

이러한 장점에도 불구하고 FCN에는 몇 가지 한계가 존재한다. 반복적인 다운샘플링은 업샘플링만으로 완전히 복구할 수 없는 세밀한 구조를 제거할 수 있다. 스킵 연결이 위치 추정 성능을 향상시키지만 모든 상황에서 정확한 객체 경계를 보장하지는 않는다. 작은 객체, 얇은 구조, 중첩된 영역 및 시각적으로 모호한 경계는 여전히 어려운 문제로 남아 있다. 최종 분할 품질은 중간 특징 맵의 해상도와 선택한 특징 융합 전략의 효과에도 영향을 받는다.

또 다른 한계는 계산 및 메모리 요구사항과 관련되어 있다. 고해상도 입력 이미지는 대규모 중간 특징 맵을 생성하므로 학습과 추론 과정에서 GPU 메모리 사용량이 증가한다. 여러 특징 융합 단계를 사용하면 추가적인 계산 연산과 메모리 전송이 필요하다. 실시간 시스템에서는 이러한 요구사항을 추론 지연 시간(Inference Latency), 처리량(Throughput) 및 하드웨어 성능과 함께 고려해야 한다. 따라서 모델 최적화와 입력 해상도 선택은 중요한 배포 의사결정 요소이다.

FCN은 이후의 이미지 분할 아키텍처, 특히 인코더-디코더 네트워크(Encoder-Decoder Network)와 다중 스케일 특징 융합 접근 방식의 중요한 기반을 마련했다. FCN의 등장은 합성곱 신경망이 이미지 수준의 분류뿐만 아니라 픽셀 수준의 조밀한 예측도 수행할 수 있음을 보여주었다. 합성곱 기반 예측, 학습 가능한 업샘플링 및 스킵 연결이라는 아키텍처 원리는 U-Net, SegNet 및 DeepLab과 같은 후속 모델에 영향을 주었다. 이러한 아키텍처는 공간적 재구성, 문맥적 이해 및 경계 정확도를 향상시키기 위해 기존 FCN의 개념을 확장했다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 FCN 기반 분할은 표면 결함 식별, 제품과 배경의 분리 및 제조 이미지 내 불규칙한 영역의 위치 파악에 활용할 수 있다. 분할 모델은 단순히 이미지에 결함이 포함되어 있는지를 판단하는 데 그치지 않고 스크래치, 균열, 얼룩 또는 손상된 표면의 공간적 범위를 추정할 수 있다. 이러한 정보는 결함 면적 측정, 품질 등급 평가 및 자동 검사 의사결정을 지원한다. 다만 FCN의 적합성은 요구되는 경계 정밀도와 검사 환경의 특성에 따라 달라진다.

로보틱스와 피지컬 AI(Physical AI) 응용 분야에서 FCN은 카메라 관측 정보를 구조화된 의미 맵(Semantic Map)으로 변환하는 기반을 제공한다. 이동 로봇은 분할 결과를 활용하여 도로, 장애물, 식생 및 작업 영역을 구분할 수 있다. 로봇 매니퓰레이터(Robotic Manipulator)는 후속 조작 작업에 필요한 객체 표면과 관련 공간 영역을 식별할 수 있다. 이미지 분할을 깊이 정보(Depth Information), 카메라 보정(Camera Calibration) 및 기하학적 처리(Geometric Processing)와 결합하면 3차원 장면 해석과 환경 인식 기반 의사결정을 지원하는 인식 파이프라인을 구축할 수 있다.

따라서 FCN의 핵심적인 기여는 특정 네트워크 아키텍처 하나에만 국한되지 않는다. FCN은 완전 합성곱 처리를 통해 합성곱 신경망이 공간 표현을 유지하고 조밀한 예측을 생성할 수 있다는 일반적인 설계 원칙을 확립했다. 여러 변형 구조는 서로 다른 깊이의 특징 맵을 결합함으로써 의미적 이해와 공간적 위치 추정 사이의 균형을 어떻게 향상시킬 수 있는지 보여주었다. 이러한 원리는 현대적인 CNN 기반 이미지 분할 시스템에서도 여전히 핵심적인 역할을 하며, 더욱 발전된 분할 아키텍처를 이해하기 위한 개념적 기반을 제공한다.

## 11.02 U Net [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

U-Net is a convolutional neural network architecture specifically designed for image segmentation, particularly when accurate localization and detailed boundary reconstruction are important. Originally introduced for biomedical image segmentation, U-Net became widely adopted because it combines contextual feature extraction with precise spatial information. Its architecture enables a network to identify meaningful structures while preserving fine details that may otherwise disappear during conventional convolutional processing.

The name U-Net comes from its characteristic encoder-decoder structure, in which the contracting path and expanding path form a shape resembling the letter U. The contracting path extracts increasingly abstract visual features by progressively reducing spatial resolution. The expanding path reconstructs high-resolution segmentation predictions from these compressed representations. Corresponding stages are connected through skip connections, allowing spatial information from earlier layers to contribute directly to later reconstruction stages.

The central motivation behind U-Net is the difficulty of maintaining precise spatial information while learning high-level semantic representations. Conventional CNN architectures often reduce feature map dimensions through pooling and strided convolution. Although this process increases the receptive field and captures broader contextual information, it can remove important details about object boundaries and small structures. U-Net addresses this limitation by transferring high-resolution feature representations from the encoder to corresponding decoder stages.

The encoder, also called the contracting path, is responsible for extracting hierarchical visual representations. It typically consists of repeated convolutional blocks followed by downsampling operations. Each convolutional block applies multiple convolution operations, commonly using small kernels, followed by nonlinear activation functions such as ReLU. These operations progressively transform low-level visual patterns into higher-level semantic representations that describe objects, structures, and spatial relationships.

In the original U-Net architecture, each contracting block generally contains two consecutive 3×3 convolutions, each followed by a ReLU activation. A 2×2 max-pooling operation then reduces the spatial dimensions by a factor of two. As the network moves deeper, spatial resolution decreases while the number of feature channels increases. This arrangement allows deeper layers to represent more complex patterns and larger contextual regions without requiring the same computational cost as processing every feature at the original resolution.

The increasing number of channels provides the network with greater representational capacity as spatial dimensions become smaller. Early layers may detect simple structures such as edges, intensity transitions, and local textures. Intermediate layers combine these features into more meaningful shapes and patterns, while deeper layers capture broader semantic structures. This hierarchical representation enables U-Net to distinguish target regions even when their local appearance is similar to surrounding background areas.

The bottleneck forms the deepest part of the U-Net architecture and connects the encoder to the decoder. At this stage, the feature maps have relatively low spatial resolution but contain highly abstract semantic information. The bottleneck captures global contextual characteristics of the image and provides the decoder with a compact representation for reconstructing the segmentation output. Its feature channels typically have greater dimensionality than those of the earlier encoder stages.

The decoder, also known as the expanding path, progressively restores spatial resolution. Each decoder stage performs an upsampling operation followed by feature fusion and convolutional processing. Upsampling increases the height and width of feature maps, allowing the network to reconstruct spatial structures that correspond more closely to the original input image. Common implementations use transposed convolution or interpolation-based upsampling to increase feature map dimensions.

After upsampling, the decoder combines the reconstructed feature representation with the corresponding encoder feature map through a skip connection. This operation is fundamental to U-Net because it allows the network to recover spatial information that may have been lost during downsampling. The encoder contributes detailed localization information, while the decoder contributes semantic context. Their combination provides a more informative representation for accurate pixel-level classification.

Skip connections in the original U-Net architecture use feature map concatenation rather than simple element-wise addition. Before concatenation, the corresponding feature maps must have compatible spatial dimensions. Their channels are combined along the channel dimension, producing a richer representation that contains information from both encoder and decoder stages. Subsequent convolutional operations learn how to integrate these complementary features for improved segmentation.

The distinction between concatenation and addition is important when understanding U-Net. Element-wise addition combines corresponding feature values and requires matching channel dimensions. Concatenation preserves the individual feature representations by placing their channels together. Although concatenation increases the number of channels and may require additional computation and memory, it allows the following convolutional layers to learn more flexible combinations of spatial and semantic information.

The original U-Net also uses cropping operations in its skip connections because its convolutional layers employ valid padding. With valid padding, convolution operations reduce the spatial dimensions of feature maps. Consequently, encoder feature maps may need to be cropped before concatenation with corresponding decoder features. Modern implementations commonly use same padding, which preserves spatial dimensions during convolution and simplifies the alignment process. The original architecture and modern implementations therefore differ in some dimensional details while retaining the same fundamental design principle.

A particularly important characteristic of U-Net is its ability to combine local detail with broader contextual understanding. The encoder progressively increases the receptive field, allowing deeper layers to understand larger image regions. The decoder restores spatial precision by integrating features from earlier stages. This combination is valuable when the target objects are small, irregular, or surrounded by visually similar structures. It also makes U-Net effective in applications where boundary accuracy is more important than identifying only the general location of an object.

The final prediction layer of U-Net typically uses a 1×1 convolution to transform the decoder\'s feature channels into the required number of output classes. For binary segmentation, the network commonly generates a single output channel representing the probability that each pixel belongs to the foreground. A sigmoid activation converts the output logits into probabilities. For multiclass segmentation, the final layer generates one channel per class, and a softmax activation produces a probability distribution across the target categories.

The output segmentation map can then be converted into a discrete mask by selecting the most probable class for each pixel. In binary segmentation, a predefined threshold is commonly applied to the predicted foreground probability. For multiclass segmentation, the class with the highest predicted probability is generally selected. The resulting mask has a spatial structure corresponding to the input image and identifies the predicted semantic region of every valid pixel.

U-Net is commonly trained using supervised learning with pixel-level annotated datasets. Each training sample contains an input image and its corresponding ground truth mask. The network predicts a segmentation map, which is compared with the ground truth to calculate a loss value. Backpropagation updates the network parameters so that the predicted pixel classifications become increasingly consistent with the annotated regions. Accurate annotations are particularly important because even small boundary errors can influence training and evaluation.

Binary cross-entropy is a common loss function for binary segmentation. It measures the difference between predicted foreground probabilities and the corresponding binary target labels. For multiclass segmentation, categorical cross-entropy or its equivalent implementation for integer class labels is commonly used. These objectives encourage the model to assign high probabilities to the correct class at each pixel. However, when foreground regions are very small relative to the background, conventional pixel-wise losses may be dominated by the majority class.

Dice loss is frequently combined with cross-entropy to improve segmentation performance under class imbalance. The Dice coefficient measures the overlap between predicted and ground truth regions, making it particularly useful when the target occupies a relatively small image area. By optimizing both pixel-level classification and region-level overlap, combined losses can provide more balanced learning signals. The selection of an appropriate objective depends on the dataset, target geometry, and operational importance of segmentation errors.

The original U-Net introduced a training strategy involving extensive data augmentation to address the limited availability of annotated biomedical images. In medical imaging, obtaining pixel-level annotations often requires expert knowledge and considerable manual effort. Geometric transformations such as rotation, scaling, and deformation can generate additional training examples while preserving the underlying semantic meaning. The original approach also emphasized elastic deformations to model variations in biological structures and improve robustness.

Data augmentation for U-Net must preserve the alignment between input images and segmentation masks. When geometric transformations are applied, the same spatial transformation must be applied to both. Continuous image intensity values can generally be transformed using bilinear interpolation, while categorical masks should use nearest-neighbor interpolation. This distinction prevents the creation of invalid class labels and ensures that the training targets remain semantically consistent.

U-Net can also benefit from transfer learning, although its original implementation was developed as a segmentation architecture rather than simply a classification backbone with a replacement output layer. Modern variants frequently incorporate pretrained encoders based on ResNet, EfficientNet, or other CNN architectures. These encoders provide useful visual representations learned from large datasets, while the decoder is trained to reconstruct task-specific segmentation masks. This approach can improve convergence and reduce the amount of annotated data required.

The original U-Net architecture was particularly successful in biomedical image analysis because it could identify fine anatomical structures with limited training data. Applications include cell segmentation, tissue analysis, organ delineation, microscopy image processing, and medical image annotation. In these tasks, small structures and irregular boundaries are often more important than broad object localization. The combination of high-resolution skip connections and contextual feature extraction makes U-Net well suited to these requirements.

Beyond medical imaging, U-Net has become widely used in industrial computer vision. Manufacturing inspection frequently requires the identification of scratches, cracks, contamination, corrosion, and other defects with irregular geometries. A classification model may indicate that a defect exists, while an object detector may provide an approximate bounding box. U-Net can generate a pixel-level defect mask, allowing the system to estimate the actual damaged area and characterize the shape of the defect more accurately.

In industrial inspection systems, U-Net can also separate products from their backgrounds, identify surface regions, and distinguish multiple material or process zones. Its ability to preserve local spatial details is useful when defects are thin, fragmented, or distributed across complex surfaces. However, performance depends on image quality, illumination stability, annotation consistency, and the representativeness of the training dataset. Production systems must also evaluate inference speed and robustness under changing operating conditions.

In robotics and Physical AI applications, U-Net can provide pixel-level environmental representations for perception and interaction. A robot may use segmentation to distinguish traversable surfaces, obstacles, manipulable objects, and operational regions. A robotic manipulation system can use object masks to identify candidate grasp regions and separate target objects from surrounding clutter. When combined with depth cameras and geometric processing, these masks can contribute to three-dimensional localization and environment-aware planning.

The relationship between U-Net and depth perception is particularly important in robotic systems. A segmentation network operating on RGB images identifies semantic regions but does not independently determine their physical distance. By associating segmentation masks with calibrated depth measurements, a system can estimate the spatial extent of objects and identify relevant three-dimensional points. This integration connects two-dimensional semantic perception with geometric scene understanding and can support grasp planning, obstacle avoidance, and spatial reasoning.

Several architectural variations have been developed to improve the original U-Net. U-Net++ introduces nested and redesigned skip pathways to reduce the semantic difference between encoder and decoder features. Attention U-Net incorporates attention mechanisms that emphasize relevant spatial regions and suppress less useful information. Residual U-Net introduces residual connections to facilitate optimization of deeper networks. These variations extend the original encoder-decoder concept while addressing specific challenges involving feature fusion, attention, and training stability.

Three-dimensional U-Net extends the original architecture to volumetric data. Instead of processing only two-dimensional image slices, it uses three-dimensional convolutions and pooling operations to capture spatial relationships across height, width, and depth. This approach is valuable for computed tomography, magnetic resonance imaging, volumetric microscopy, and other applications in which structures extend across multiple image slices. However, three-dimensional feature processing substantially increases memory and computational requirements.

U-Net also has limitations that must be considered during architecture selection. The repeated encoder-decoder operations can require substantial memory, especially when processing high-resolution images. Skip connections retain large feature maps from earlier stages, increasing memory consumption during training and inference. The decoder also introduces additional computational operations. These requirements may become significant when the network must operate on embedded devices or within strict real-time processing constraints.

Another challenge is the possibility of inaccurate segmentation when object boundaries are visually ambiguous or when the target has extremely small spatial dimensions. Although skip connections preserve localization information, they cannot compensate completely for insufficient image resolution, poor annotations, or inadequate training examples. Small defects may disappear during early feature extraction, while visually similar background patterns may produce false-positive regions. Appropriate image acquisition, dataset design, and evaluation are therefore essential.

For practical deployment, U-Net should be evaluated using both segmentation accuracy and computational performance. Pixel accuracy, Intersection over Union, mean Intersection over Union, and the Dice coefficient provide complementary measurements of prediction quality. Inference latency, throughput, GPU memory usage, and model size are also important operational indicators. The optimal configuration depends on the required boundary precision, image resolution, processing frequency, and available hardware.

U-Net can be optimized through input resolution selection, mixed-precision inference, model pruning, and quantization. Lightweight encoder backbones can reduce computation, while carefully designed decoder structures can limit unnecessary feature processing. ONNX and TensorRT-based deployment pipelines may further improve inference performance on compatible NVIDIA hardware. However, optimization must preserve the spatial accuracy required by the application, particularly when small defects or thin structures are important.

In summary, U-Net established an influential encoder-decoder architecture for pixel-level image segmentation. Its defining contribution is the use of skip connections to combine high-level semantic information from deeper layers with detailed spatial information from earlier layers. The contracting path extracts hierarchical representations, the bottleneck captures contextual information, and the expanding path reconstructs high-resolution segmentation outputs. This design provides an effective balance between semantic understanding and precise localization.

The importance of U-Net extends beyond its original biomedical applications. Its architectural principles have influenced industrial inspection, robotics, autonomous systems, remote sensing, and other computer vision domains that require accurate spatial understanding. By combining hierarchical convolutional feature extraction, skip connections, and dense prediction, U-Net provides a flexible foundation for developing segmentation systems that transform raw visual observations into structured information suitable for measurement, perception, and intelligent decision-making.

U-Net은 이미지 분할(Image Segmentation)을 위해 특별히 설계된 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처로, 정확한 위치 추정과 세밀한 경계 복원이 중요한 작업에 적합하다. 원래 생의학 이미지 분할(Biomedical Image Segmentation)을 위해 개발되었으며, 문맥적 특징 추출과 정밀한 공간 정보 보존을 결합한다는 점에서 널리 활용되기 시작했다. U-Net의 아키텍처는 중요한 구조를 식별하면서도 기존 합성곱 처리 과정에서 손실될 수 있는 세밀한 정보를 보존할 수 있도록 한다.

U-Net이라는 이름은 수축 경로(Contracting Path)와 확장 경로(Expanding Path)가 알파벳 U와 유사한 형태를 이루는 인코더-디코더 구조(Encoder-Decoder Architecture)에서 유래했다. 수축 경로는 공간 해상도를 점진적으로 낮추면서 점점 더 추상적인 시각적 특징을 추출한다. 확장 경로는 압축된 표현으로부터 고해상도의 분할 예측 결과를 복원한다. 각 대응 단계는 스킵 연결(Skip Connection)을 통해 연결되며, 이를 통해 초기 계층에서 추출한 공간 정보가 이후의 복원 단계에 직접 전달된다.

U-Net의 핵심적인 설계 목적은 고수준의 의미적 표현을 학습하는 동시에 정밀한 공간 정보를 유지하기 어렵다는 문제를 해결하는 것이다. 기존 CNN 아키텍처는 풀링(Pooling)과 스트라이드 합성곱(Strided Convolution)을 통해 특징 맵의 크기를 줄이는 경우가 많다. 이러한 과정은 수용 영역(Receptive Field)을 확대하고 더 넓은 문맥 정보를 포착하는 데 효과적이지만, 객체 경계와 작은 구조에 관한 중요한 세부 정보를 제거할 수 있다. U-Net은 인코더의 고해상도 특징 표현을 대응하는 디코더 단계로 전달함으로써 이러한 한계를 해결한다.

인코더(Encoder)는 수축 경로(Contracting Path)라고도 하며, 계층적인 시각적 표현을 추출하는 역할을 담당한다. 일반적으로 반복적인 합성곱 블록(Convolutional Block)과 다운샘플링(Downsampling) 연산으로 구성된다. 각 합성곱 블록은 여러 번의 합성곱 연산을 수행하며, 일반적으로 ReLU와 같은 비선형 활성화 함수(Nonlinear Activation Function)를 적용한다. 이러한 연산을 통해 저수준의 시각적 패턴은 객체, 구조 및 공간적 관계를 설명하는 고수준의 의미적 표현으로 점진적으로 변환된다.

초기 U-Net 아키텍처에서 각 수축 블록은 일반적으로 두 번의 연속적인 3×3 합성곱 연산으로 구성되며, 각 연산 뒤에는 ReLU 활성화 함수가 적용된다. 이후 2×2 최대 풀링(Max Pooling) 연산을 수행하여 공간적 차원을 절반으로 줄인다. 네트워크가 깊어질수록 공간 해상도는 감소하고 특징 채널(Feature Channel)의 수는 증가한다. 이러한 구조는 원본 해상도에서 모든 연산을 수행하는 것과 동일한 계산 비용을 요구하지 않으면서도 더 복잡한 패턴과 넓은 문맥 영역을 표현할 수 있도록 한다.

채널 수의 증가는 공간적 차원이 감소하는 과정에서 네트워크의 표현 능력을 확대한다. 초기 계층은 에지, 명암 변화 및 국소적인 질감과 같은 단순한 구조를 탐지할 수 있다. 중간 계층은 이러한 특징을 결합하여 더욱 의미 있는 형태와 패턴을 구성하며, 깊은 계층은 더 넓은 의미적 구조를 포착한다. 이러한 계층적 표현을 통해 U-Net은 주변 배경 영역과 국소적인 외형이 유사한 경우에도 대상 영역을 구분할 수 있다.

병목 계층(Bottleneck)은 U-Net 아키텍처의 가장 깊은 부분으로, 인코더와 디코더를 연결한다. 이 단계의 특징 맵은 상대적으로 낮은 공간 해상도를 가지지만 매우 추상화된 의미 정보를 포함한다. 병목 계층은 이미지의 전역적인 문맥 특성(Global Contextual Characteristics)을 포착하고, 디코더가 분할 출력을 재구성할 수 있도록 압축된 표현을 제공한다. 일반적으로 이 단계의 특징 채널 수는 초기 인코더 단계보다 많다.

디코더(Decoder)는 확장 경로(Expanding Path)라고도 하며, 공간 해상도를 점진적으로 복원하는 역할을 담당한다. 각 디코더 단계는 업샘플링 연산을 수행한 다음 특징 융합(Feature Fusion)과 합성곱 처리를 진행한다. 업샘플링은 특징 맵의 높이와 너비를 증가시켜 네트워크가 입력 이미지의 원래 크기에 더욱 가까운 공간 구조를 복원할 수 있도록 한다. 일반적인 구현에서는 전치 합성곱(Transposed Convolution) 또는 보간법 기반 업샘플링(Interpolation-based Upsampling)을 사용하여 특징 맵의 크기를 증가시킨다.

업샘플링 이후 디코더는 스킵 연결을 통해 복원된 특징 표현과 대응하는 인코더 특징 맵을 결합한다. 이 연산은 다운샘플링 과정에서 손실되었을 수 있는 공간 정보를 복구할 수 있도록 한다는 점에서 U-Net의 핵심적인 특징이다. 인코더는 세밀한 위치 정보를 제공하고, 디코더는 의미적 문맥 정보를 제공한다. 이 두 표현을 결합하면 정확한 픽셀 수준 분류에 필요한 더욱 풍부한 특징 표현을 얻을 수 있다.

초기 U-Net 아키텍처의 스킵 연결은 단순한 원소별 덧셈(Element-wise Addition)이 아니라 특징 맵 연결(Feature Map Concatenation) 방식을 사용한다. 연결하기 전에 대응하는 특징 맵의 공간적 크기가 서로 호환되어야 한다. 각 특징 맵의 채널은 채널 차원을 따라 결합되어 인코더와 디코더 양쪽의 정보를 포함하는 풍부한 표현을 생성한다. 이후의 합성곱 연산은 정확한 분할 성능을 향상시키기 위해 이러한 상호 보완적인 특징을 통합하는 방법을 학습한다.

U-Net을 이해할 때 연결(Concatenation)과 덧셈(Addition)의 차이를 구분하는 것은 중요하다. 원소별 덧셈은 대응하는 특징값을 결합하며, 채널 차원의 크기가 일치해야 한다. 반면 연결은 각 특징 표현을 그대로 보존하면서 채널을 함께 배치한다. 연결 방식은 채널 수를 증가시켜 추가적인 연산과 메모리를 요구할 수 있지만, 이후 합성곱 계층이 공간 정보와 의미 정보를 더욱 유연하게 조합할 수 있도록 한다.

초기 U-Net은 유효 패딩(Valid Padding)을 사용하는 합성곱 계층으로 인해 스킵 연결에서 크롭(Cropping) 연산도 사용한다. 유효 패딩을 적용하면 합성곱 연산 이후 특징 맵의 공간적 차원이 감소한다. 따라서 인코더의 특징 맵을 대응하는 디코더 특징과 연결하기 전에 일부 영역을 잘라내야 할 수 있다. 현대적인 구현에서는 합성곱 과정에서 공간적 차원을 유지하는 동일 패딩(Same Padding)을 사용하는 경우가 많으며, 이를 통해 차원 정렬 과정이 단순해진다. 따라서 초기 아키텍처와 현대적인 구현은 일부 차원 처리 방식에서 차이가 있지만 기본적인 설계 원리는 동일하다.

U-Net의 특히 중요한 특징은 국소적인 세부 정보와 넓은 문맥적 이해를 결합할 수 있다는 점이다. 인코더는 수용 영역을 점진적으로 확대하여 깊은 계층이 더 넓은 이미지 영역을 이해할 수 있도록 한다. 디코더는 초기 단계의 특징을 통합하여 공간적 정밀도를 복원한다. 이러한 결합은 대상 객체가 작거나 불규칙하거나 주변 영역과 시각적으로 유사한 경우에 유용하다. 또한 객체의 대략적인 위치만 식별하는 것보다 경계 정확도가 중요한 응용 분야에서 U-Net의 효과를 높여준다.

U-Net의 최종 예측 계층(Final Prediction Layer)은 일반적으로 1×1 합성곱을 사용하여 디코더의 특징 채널을 필요한 출력 클래스 수로 변환한다. 이진 분할(Binary Segmentation)의 경우 네트워크는 일반적으로 각 픽셀이 전경에 속할 확률을 나타내는 하나의 출력 채널을 생성한다. 시그모이드 활성화 함수(Sigmoid Activation Function)는 출력 로짓(Logits)을 확률로 변환한다. 다중 클래스 분할(Multiclass Segmentation)의 경우 최종 계층은 클래스별로 하나의 채널을 생성하며, 소프트맥스 활성화 함수(Softmax Activation Function)가 대상 범주에 대한 확률 분포를 계산한다.

이후 예측된 분할 맵(Segmentation Map)은 각 픽셀에서 가장 높은 확률을 가진 클래스를 선택하여 이산적인 마스크(Discrete Mask)로 변환할 수 있다. 이진 분할에서는 예측된 전경 확률에 미리 정의된 임계값(Threshold)을 적용하는 것이 일반적이다. 다중 클래스 분할에서는 일반적으로 가장 높은 예측 확률을 가진 클래스를 선택한다. 이렇게 생성된 마스크는 입력 이미지와 대응하는 공간 구조를 가지며, 모든 유효 픽셀에 대해 예측된 의미 영역을 나타낸다.

U-Net은 일반적으로 픽셀 수준의 어노테이션이 포함된 데이터셋을 사용하여 지도 학습(Supervised Learning) 방식으로 학습한다. 각 학습 샘플은 입력 이미지와 이에 대응하는 정답 마스크(Ground Truth Mask)로 구성된다. 네트워크는 분할 맵을 예측하고, 이를 정답과 비교하여 손실값(Loss Value)을 계산한다. 역전파(Backpropagation)는 예측된 픽셀 분류가 어노테이션된 영역과 점점 더 일치하도록 네트워크 파라미터를 갱신한다. 작은 경계 오류도 학습과 평가에 영향을 줄 수 있으므로 정확한 어노테이션이 특히 중요하다.

이진 교차 엔트로피(Binary Cross-Entropy)는 이진 분할에 널리 사용되는 손실 함수이다. 예측된 전경 확률과 이에 대응하는 이진 정답 레이블 사이의 차이를 측정한다. 다중 클래스 분할에서는 범주형 교차 엔트로피(Categorical Cross-Entropy) 또는 정수형 클래스 레이블을 처리하는 이에 상응하는 구현 방식이 일반적으로 사용된다. 이러한 목적 함수는 각 픽셀에서 올바른 클래스에 높은 확률을 할당하도록 학습을 유도한다. 그러나 전경 영역이 배경에 비해 매우 작은 경우에는 일반적인 픽셀 단위 손실이 다수 클래스를 중심으로 학습되는 문제가 발생할 수 있다.

Dice 손실(Dice Loss)은 클래스 불균형(Class Imbalance)이 존재하는 환경에서 분할 성능을 향상시키기 위해 교차 엔트로피와 함께 자주 사용된다. Dice 계수(Dice Coefficient)는 예측 영역과 정답 영역 사이의 중첩 정도를 측정하므로 대상 영역이 이미지에서 상대적으로 작은 비율을 차지하는 경우 특히 유용하다. 픽셀 수준의 분류와 영역 수준의 중첩을 함께 최적화하면 더욱 균형 잡힌 학습 신호를 제공할 수 있다. 적절한 목적 함수의 선택은 데이터셋, 대상의 기하학적 특성 및 분할 오류의 실제 중요도에 따라 달라진다.

초기 U-Net은 어노테이션된 생의학 이미지의 제한적인 가용성을 해결하기 위해 광범위한 데이터 증강(Data Augmentation)을 활용하는 학습 전략을 도입했다. 의료 영상에서는 픽셀 수준의 어노테이션을 확보하기 위해 전문 지식과 상당한 수작업이 필요한 경우가 많다. 회전, 스케일 조정 및 변형과 같은 기하학적 변환(Geometric Transformation)은 원래의 의미를 유지하면서 추가적인 학습 데이터를 생성할 수 있다. 초기 U-Net은 생물학적 구조의 변화를 모델링하고 강건성(Robustness)을 향상시키기 위해 탄성 변형(Elastic Deformation)도 강조했다.

U-Net의 데이터 증강에서는 입력 이미지와 분할 마스크 사이의 정렬 관계를 반드시 유지해야 한다. 기하학적 변환을 적용할 때는 이미지와 마스크에 동일한 공간 변환을 적용해야 한다. 연속적인 이미지 강도 값은 일반적으로 쌍선형 보간(Bilinear Interpolation)을 사용하여 변환할 수 있지만, 범주형 마스크에는 최근접 이웃 보간(Nearest-Neighbor Interpolation)을 사용해야 한다. 이러한 구분은 유효하지 않은 클래스 레이블이 생성되는 것을 방지하고 학습 정답의 의미적 일관성을 유지한다.

U-Net은 전이 학습(Transfer Learning)의 이점도 얻을 수 있다. 다만 초기 U-Net은 단순히 분류 백본의 출력 계층을 교체한 구조가 아니라 독립적인 이미지 분할 아키텍처로 개발되었다. 현대적인 변형 모델은 ResNet, EfficientNet 또는 기타 CNN 아키텍처를 사전 학습된 인코더(Pretrained Encoder)로 사용하는 경우가 많다. 이러한 인코더는 대규모 데이터셋에서 학습한 유용한 시각적 표현을 제공하며, 디코더는 작업별 분할 마스크를 재구성하도록 학습된다. 이러한 접근 방식은 수렴을 개선하고 필요한 어노테이션 데이터의 양을 줄이는 데 도움이 될 수 있다.

초기 U-Net 아키텍처는 제한된 학습 데이터만으로도 세밀한 해부학적 구조를 식별할 수 있었기 때문에 생의학 이미지 분석(Biomedical Image Analysis)에서 특히 성공적이었다. 주요 응용 분야에는 세포 분할(Cell Segmentation), 조직 분석(Tissue Analysis), 장기 경계 추출(Organ Delineation), 현미경 이미지 처리(Microscopy Image Processing) 및 의료 영상 어노테이션이 포함된다. 이러한 작업에서는 넓은 객체의 위치를 파악하는 것보다 작은 구조와 불규칙한 경계를 정확하게 식별하는 것이 더 중요한 경우가 많다. 고해상도 스킵 연결과 문맥적 특징 추출을 결합한 U-Net은 이러한 요구사항에 적합하다.

의료 영상 분야를 넘어 U-Net은 산업용 컴퓨터 비전(Industrial Computer Vision)에서도 널리 활용되고 있다. 제조 검사에서는 불규칙한 형태를 가진 스크래치, 균열, 오염, 부식 및 기타 결함을 식별해야 하는 경우가 많다. 분류 모델은 결함의 존재 여부를 판단할 수 있고, 객체 탐지 모델(Object Detection Model)은 대략적인 경계 상자를 제공할 수 있다. 반면 U-Net은 픽셀 수준의 결함 마스크를 생성하여 실제 손상 영역의 면적을 추정하고 결함의 형태를 더욱 정확하게 분석할 수 있도록 한다.

산업 검사 시스템에서 U-Net은 제품과 배경을 분리하고, 표면 영역을 식별하며, 서로 다른 재료 영역이나 공정 영역을 구분하는 데에도 활용할 수 있다. 국소적인 공간 정보를 보존하는 능력은 결함이 가늘거나 여러 부분으로 분리되어 있거나 복잡한 표면에 분포하는 경우 특히 유용하다. 그러나 성능은 이미지 품질, 조명의 안정성, 어노테이션의 일관성 및 학습 데이터셋의 대표성에 따라 달라진다. 실제 생산 시스템에서는 변화하는 운영 조건에서 추론 속도와 강건성도 함께 평가해야 한다.

로보틱스와 피지컬 AI(Physical AI) 응용 분야에서 U-Net은 인식과 상호작용을 위한 픽셀 수준의 환경 표현을 제공할 수 있다. 로봇은 이미지 분할을 사용하여 주행 가능한 표면, 장애물, 조작 가능한 객체 및 작업 영역을 구분할 수 있다. 로봇 조작 시스템(Robotic Manipulation System)은 객체 마스크를 사용하여 후보 파지 영역을 식별하고 주변의 복잡한 환경으로부터 대상 객체를 분리할 수 있다. 깊이 카메라(Depth Camera) 및 기하학적 처리(Geometric Processing)와 결합하면 이러한 마스크는 3차원 위치 추정과 환경 인식 기반 계획(Environment-aware Planning)에 기여할 수 있다.

U-Net과 깊이 인식(Depth Perception)의 관계는 로봇 시스템에서 특히 중요하다. RGB 이미지에서 작동하는 분할 네트워크는 의미적 영역을 식별하지만, 그 자체로 객체의 실제 거리를 결정하지는 못한다. 분할 마스크를 보정된 깊이 측정값(Calibrated Depth Measurement)과 연결하면 시스템은 객체의 공간적 범위를 추정하고 관련된 3차원 지점을 식별할 수 있다. 이러한 통합은 2차원 의미 인식과 기하학적 장면 이해(Geometric Scene Understanding)를 연결하며, 파지 계획(Grasp Planning), 장애물 회피(Obstacle Avoidance) 및 공간 추론(Spatial Reasoning)을 지원할 수 있다.

초기 U-Net을 개선하기 위해 여러 가지 아키텍처 변형이 개발되었다. U-Net++는 인코더와 디코더 특징 사이의 의미적 차이를 줄이기 위해 중첩된 스킵 경로(Nested Skip Pathway)를 도입하고 연결 구조를 재설계했다. Attention U-Net은 중요한 공간 영역을 강조하고 상대적으로 유용하지 않은 정보를 억제하는 어텐션 메커니즘(Attention Mechanism)을 통합한다. Residual U-Net은 더 깊은 네트워크의 최적화를 용이하게 하기 위해 잔차 연결(Residual Connection)을 도입한다. 이러한 변형은 특징 융합, 어텐션 및 학습 안정성과 관련된 특정 문제를 해결하면서 기존 인코더-디코더 개념을 확장한다.

3차원 U-Net(3D U-Net)은 원래 아키텍처를 체적 데이터(Volumetric Data)로 확장한 구조이다. 2차원 이미지 슬라이스만 처리하는 대신 3차원 합성곱과 풀링 연산을 사용하여 높이, 너비 및 깊이 방향의 공간적 관계를 포착한다. 이 접근 방식은 컴퓨터 단층 촬영(Computed Tomography, CT), 자기공명영상(Magnetic Resonance Imaging, MRI), 체적 현미경 영상(Volumetric Microscopy) 및 여러 이미지 슬라이스에 걸쳐 구조가 확장되는 기타 응용 분야에 유용하다. 그러나 3차원 특징 처리는 메모리와 계산 요구사항을 상당히 증가시킨다.

U-Net에는 아키텍처를 선택할 때 고려해야 할 몇 가지 한계도 존재한다. 반복적인 인코더-디코더 연산은 특히 고해상도 이미지를 처리할 때 상당한 메모리를 요구할 수 있다. 스킵 연결은 초기 단계의 대규모 특징 맵을 보존하므로 학습과 추론 과정에서 메모리 사용량이 증가한다. 디코더 역시 추가적인 계산 연산을 발생시킨다. 이러한 요구사항은 임베디드 장치(Embedded Device)에서 작동하거나 엄격한 실시간 처리 제약을 충족해야 하는 경우 더욱 중요해진다.

또 다른 문제는 객체 경계가 시각적으로 모호하거나 대상의 공간적 크기가 극도로 작은 경우 부정확한 분할이 발생할 수 있다는 점이다. 스킵 연결이 위치 정보를 보존하더라도 이미지 해상도가 충분하지 않거나 어노테이션 품질이 낮거나 학습 사례가 부족한 상황까지 완전히 해결할 수는 없다. 작은 결함은 초기 특징 추출 과정에서 사라질 수 있으며, 시각적으로 유사한 배경 패턴은 거짓 양성 영역(False-positive Region)을 생성할 수 있다. 따라서 적절한 이미지 획득, 데이터셋 설계 및 평가가 필수적이다.

실제 배포를 위해서는 분할 정확도와 계산 성능을 함께 평가해야 한다. 픽셀 정확도(Pixel Accuracy), 교집합 대비 합집합(Intersection over Union, IoU), 평균 교집합 대비 합집합(Mean Intersection over Union, mIoU) 및 Dice 계수(Dice Coefficient)는 예측 품질을 상호 보완적으로 측정한다. 추론 지연 시간(Inference Latency), 처리량(Throughput), GPU 메모리 사용량 및 모델 크기(Model Size)도 중요한 운영 지표이다. 최적의 구성은 요구되는 경계 정밀도, 이미지 해상도, 처리 빈도 및 사용 가능한 하드웨어에 따라 결정된다.

U-Net은 입력 해상도 선택, 혼합 정밀도 추론(Mixed-Precision Inference), 모델 가지치기(Model Pruning) 및 양자화(Quantization)를 통해 최적화할 수 있다. 경량 인코더 백본(Lightweight Encoder Backbone)은 계산량을 줄일 수 있으며, 신중하게 설계된 디코더 구조는 불필요한 특징 처리를 제한할 수 있다. ONNX와 TensorRT 기반 배포 파이프라인은 호환되는 NVIDIA 하드웨어에서 추론 성능을 추가로 향상시킬 수 있다. 그러나 작은 결함이나 가느다란 구조가 중요한 경우에는 최적화 과정에서도 응용 분야에 필요한 공간적 정확도를 유지해야 한다.

요약하면 U-Net은 픽셀 수준의 이미지 분할을 위한 영향력 있는 인코더-디코더 아키텍처를 확립했다. 가장 중요한 특징은 깊은 계층에서 추출한 고수준의 의미 정보와 초기 계층에서 보존한 세밀한 공간 정보를 스킵 연결을 통해 결합한다는 점이다. 수축 경로는 계층적인 표현을 추출하고, 병목 계층은 문맥 정보를 포착하며, 확장 경로는 고해상도의 분할 출력을 재구성한다. 이러한 설계는 의미적 이해와 정밀한 위치 추정 사이에서 효과적인 균형을 제공한다.

U-Net의 중요성은 초기 생의학 응용 분야를 넘어선다. U-Net의 아키텍처 원리는 산업 검사, 로보틱스, 자율 시스템, 원격 탐사 및 정확한 공간 이해가 필요한 다양한 컴퓨터 비전 분야에 영향을 주었다. 계층적인 합성곱 특징 추출, 스킵 연결 및 조밀한 예측을 결합함으로써 U-Net은 원시 시각 정보를 측정, 인식 및 지능적인 의사결정에 활용할 수 있는 구조화된 정보로 변환하는 분할 시스템을 개발하기 위한 유연한 기반을 제공한다.

## 11.03 SegNet and DeepLab

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

SegNet and DeepLab are two influential convolutional neural network architectures developed to address important challenges in semantic image segmentation. Both architectures aim to generate pixel-level predictions while preserving sufficient spatial information to identify object boundaries and semantic regions. However, they approach the segmentation problem through different architectural strategies. SegNet emphasizes efficient spatial reconstruction using pooling indices retained from the encoder, whereas DeepLab focuses on expanding contextual understanding through dilated convolutions and multiscale feature extraction.

Semantic segmentation requires a model to assign a semantic category to every pixel in an input image. Unlike image classification, which predicts a category for the entire image, segmentation must preserve the spatial relationships between objects, surfaces, and background regions. This requirement creates a fundamental architectural challenge because conventional CNNs progressively reduce spatial resolution to extract increasingly abstract features. SegNet and DeepLab introduce different mechanisms to balance semantic understanding, localization accuracy, and computational efficiency.

SegNet was designed primarily for pixel-level scene understanding, particularly in applications such as autonomous driving and urban scene analysis. Its architecture follows an encoder-decoder structure in which the encoder extracts hierarchical features and the decoder reconstructs spatially detailed segmentation maps. A defining characteristic of SegNet is its use of pooling indices recorded during max-pooling operations. These indices provide information about the locations of maximum activation values and help the decoder reconstruct higher-resolution feature maps without storing every encoder activation.

The encoder of SegNet is commonly based on the convolutional stages of VGG16. It contains multiple convolutional layers organized into successive blocks, followed by batch normalization and nonlinear activation functions. Max-pooling operations reduce the spatial dimensions of feature maps while increasing the effective receptive field. As the network becomes deeper, it captures increasingly abstract representations of the input scene. The resulting features contain semantic information that supports the classification of roads, vehicles, pedestrians, buildings, and other scene components.

During max-pooling, each local region is reduced to its maximum activation value. In addition to producing the pooled feature map, SegNet records the position of the maximum value within each pooling region. These recorded positions are called pooling indices. Instead of preserving all high-resolution feature activations from the encoder, SegNet retains these indices and uses them during decoding. This design reduces the memory required to transfer spatial information from the encoder to the decoder.

The decoder reconstructs spatial resolution by performing non-linear upsampling using the stored pooling indices. Each decoder stage expands the lower-resolution feature map by placing its activation values at the positions indicated by the corresponding encoder pooling indices. Locations that do not receive an activation are initialized to zero. This operation produces sparse upsampled feature maps that are subsequently processed by convolutional layers. Through repeated decoding stages, the network progressively restores spatial dimensions until it produces a segmentation map.

The use of pooling indices distinguishes SegNet from architectures that rely primarily on learned transposed convolution for upsampling. SegNet does not need to learn the precise spatial locations of maximum activations during decoding because these locations have already been recorded by the encoder. The decoder therefore uses a relatively memory-efficient mechanism for recovering spatial structure. However, the reconstructed feature maps may initially contain sparse activation patterns, requiring additional convolutional processing to generate meaningful dense representations.

SegNet typically uses convolutional layers in the decoder to transform the upsampled feature maps into progressively refined representations. Batch normalization and nonlinear activation functions support stable feature processing. The final decoder output is transformed into class-specific score maps, commonly through a pixel-wise classification layer. A softmax function converts these scores into class probabilities, allowing the network to assign a semantic category to each pixel.

One important advantage of SegNet is its relatively efficient memory usage during inference. Conventional encoder-decoder architectures may retain large feature maps from multiple encoder stages for direct concatenation with decoder features. SegNet instead stores pooling indices, which generally require less memory than retaining complete feature maps. This characteristic can be useful in systems with limited memory capacity, including embedded platforms and real-time visual perception systems.

However, pooling indices preserve the locations of maximum activations rather than the complete spatial information of the original feature maps. Consequently, some fine-grained information may be lost during encoding and cannot be fully reconstructed during decoding. This limitation can affect the accuracy of thin structures, small objects, and precise object boundaries. Although subsequent convolutional layers refine the reconstructed features, the decoder cannot recover information that was completely discarded during downsampling.

SegNet is particularly suitable for scene understanding tasks in which computational efficiency and structured spatial prediction are important. In autonomous driving, it can distinguish road surfaces, sidewalks, buildings, vehicles, and pedestrians. In robotics, similar segmentation outputs can support navigation, obstacle identification, and environmental region classification. Its architecture provides a practical balance between feature extraction, spatial reconstruction, and memory requirements, although the required performance must be evaluated for each deployment environment.

DeepLab represents another major development in CNN-based semantic segmentation. Rather than relying primarily on pooling indices, DeepLab focuses on preserving spatial resolution while expanding the receptive field and capturing contextual information at multiple scales. Its architecture introduces dilated convolution, also known as atrous convolution, as a central mechanism for extracting features without requiring additional downsampling. This approach allows the network to capture broader contextual information while maintaining relatively detailed spatial representations.

Standard convolution applies a filter to neighboring input positions using a continuous sequence of sampling locations. Dilated convolution introduces spaces between filter elements, effectively increasing the receptive field without proportionally increasing the number of filter parameters. A dilation rate determines the spacing between sampled positions. For example, a larger dilation rate allows a small convolution kernel to cover a wider region of the input feature map while retaining the same number of learned weights.

The main advantage of dilated convolution is that it expands contextual understanding without necessarily reducing feature map resolution. In conventional CNN architectures, increasing the receptive field often requires additional pooling or strided convolution. These operations reduce spatial dimensions and may remove important boundary information. Dilated convolution provides an alternative by increasing the effective filter coverage while maintaining the existing feature map dimensions when appropriate padding is applied.

DeepLab uses this mechanism to address the trade-off between spatial precision and contextual information. A segmentation network must recognize the semantic meaning of a region while determining its exact spatial extent. A small receptive field may provide insufficient context to distinguish visually similar objects, while excessive downsampling can make accurate boundary reconstruction difficult. Dilated convolution allows DeepLab to capture information from larger image regions without requiring the same degree of spatial reduction.

An important component of DeepLab is Atrous Spatial Pyramid Pooling, commonly known as ASPP. ASPP applies multiple parallel convolutional operations using different dilation rates to the same input feature representation. Each branch captures contextual information at a different spatial scale. The resulting feature maps are combined to construct a representation that contains information from both local structures and broader contextual regions.

ASPP is particularly useful because objects in real-world images can vary substantially in size. A segmentation model may need to identify small distant pedestrians, medium-sized vehicles, and large buildings within the same scene. A single convolutional receptive field may not capture all these structures effectively. By processing features with multiple dilation rates, ASPP allows the network to represent objects and regions at different spatial scales.

The output features from the ASPP branches are generally concatenated along the channel dimension and processed through additional convolutional layers. Some implementations also include an image-level pooling branch to introduce global contextual information. This branch summarizes the feature representation across the entire spatial region and provides a complementary global description. Combining local, multiscale, and global information improves the network\'s ability to interpret complex scenes.

The original DeepLab architecture evolved through several important versions. Early DeepLab models introduced atrous convolution and fully connected conditional random fields to improve segmentation quality. DeepLabv2 expanded multiscale feature extraction through ASPP, while DeepLabv3 refined the ASPP structure and improved the use of image-level contextual information. DeepLabv3+ introduced an encoder-decoder structure that combines the strengths of atrous convolution and spatial feature reconstruction.

Conditional Random Fields, commonly abbreviated as CRFs, were used in early DeepLab systems as a post-processing mechanism to refine segmentation boundaries. A CRF considers both the network\'s class predictions and relationships between neighboring pixels. Pixels with similar visual characteristics and spatial proximity may be encouraged to receive consistent labels, while strong image boundaries can help separate different semantic regions. This process can improve object boundary alignment, although it introduces additional computational requirements.

DeepLabv3+ incorporates a decoder that refines segmentation boundaries using low-level features from earlier network stages. The encoder extracts high-level contextual information using dilated convolution and ASPP. The decoder combines these features with higher-resolution low-level representations after appropriate spatial alignment and channel reduction. Additional convolutional processing produces more precise segmentation predictions. This design improves the localization of object boundaries while preserving the contextual advantages of DeepLabv3.

The backbone used by DeepLab can vary depending on the implementation and computational requirements. Common choices include ResNet and Xception-based architectures. These backbones extract hierarchical visual features, while the DeepLab components perform multiscale contextual processing and spatial reconstruction. The selection of a backbone affects model capacity, computational cost, inference latency, and segmentation accuracy. Lightweight alternatives can be considered when deployment requires efficient processing on edge hardware.

The distinction between SegNet and DeepLab is primarily related to how each architecture preserves and reconstructs spatial information. SegNet records max-pooling indices and uses them to guide decoder upsampling. DeepLab expands contextual coverage through dilated convolution and combines multiscale information through ASPP. SegNet therefore emphasizes memory-efficient reconstruction based on encoder pooling information, while DeepLab emphasizes contextual feature extraction and multiscale semantic understanding.

Both architectures are trained using images paired with pixel-level ground truth segmentation masks. During training, the network generates class score maps and compares them with the annotated labels. Categorical cross-entropy is commonly used for multiclass semantic segmentation. The loss is calculated across valid pixels and propagated through the network using backpropagation. Appropriate treatment of class imbalance, ignored labels, and difficult boundary regions is important for obtaining reliable segmentation results.

Data preparation has a significant influence on the performance of both SegNet and DeepLab. Training images and masks must remain spatially aligned during resizing, cropping, rotation, and other augmentation operations. Nearest-neighbor interpolation should generally be used when resizing categorical segmentation masks to avoid generating invalid class identifiers. The dataset should also contain sufficient variation in illumination, object scale, background appearance, and environmental conditions to support generalization.

Segmentation evaluation commonly uses pixel accuracy, Intersection over Union, mean Intersection over Union, and the Dice coefficient. Pixel accuracy measures the proportion of correctly classified pixels, while IoU measures the overlap between predicted and ground truth regions. Mean IoU provides a class-level average that helps identify performance differences between categories. For industrial and robotic applications, evaluation should also consider small-object accuracy, boundary quality, false-positive regions, and the consequences of missed detections.

In industrial computer vision, SegNet and DeepLab can support the segmentation of products, surfaces, manufacturing regions, and defects. SegNet may be appropriate when memory efficiency is an important constraint and the target regions have relatively stable spatial characteristics. DeepLab can be advantageous when objects have substantial scale variation or require broader contextual understanding. For example, identifying small cracks alongside large damaged regions may benefit from the multiscale feature extraction provided by ASPP.

In robotic perception, both architectures can generate semantic representations of the environment. SegNet can support efficient classification of road surfaces, obstacles, and scene regions, while DeepLab can provide stronger contextual understanding in complex environments containing objects at different distances and scales. When segmentation outputs are combined with depth measurements, camera calibration, and geometric processing, they can support three-dimensional scene interpretation and environment-aware planning.

Deployment on edge devices introduces additional engineering considerations. SegNet\'s pooling-index mechanism can reduce the memory required for encoder-decoder feature transfer, while DeepLab\'s ASPP and multiscale processing may introduce additional computation. The actual performance depends on the selected backbone, input resolution, channel dimensions, numerical precision, and hardware acceleration. Model evaluation should therefore include not only segmentation accuracy but also inference latency, throughput, memory consumption, and power requirements.

Modern optimization techniques can improve the deployment efficiency of both architectures. Mixed-precision inference reduces memory consumption and can accelerate compatible hardware operations. Quantization converts model weights and activations into lower-precision numerical representations, potentially improving inference efficiency. ONNX export and TensorRT optimization can further accelerate inference on compatible NVIDIA platforms. However, any optimization must be validated to ensure that segmentation boundaries and small-object recognition remain sufficiently accurate.

SegNet and DeepLab demonstrate two complementary approaches to CNN-based semantic segmentation. SegNet uses recorded pooling indices to reconstruct spatial feature maps efficiently, while DeepLab employs dilated convolution and multiscale contextual processing to improve semantic understanding across different object sizes. Both architectures extend the principles established by fully convolutional networks and provide important design alternatives for dense visual prediction.

Understanding these architectures provides a foundation for selecting segmentation models according to application requirements. Systems prioritizing memory efficiency and structured scene reconstruction may benefit from SegNet, while applications requiring multiscale contextual understanding and improved spatial representation may favor DeepLab. Their architectural principles remain relevant to industrial inspection, autonomous systems, robotics, and Physical AI, where accurate pixel-level perception is an important foundation for measurement, navigation, manipulation, and intelligent decision-making.

SegNet과 DeepLab은 시맨틱 이미지 분할(Semantic Image Segmentation)의 중요한 과제를 해결하기 위해 개발된 대표적인 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처이다. 두 아키텍처 모두 객체 경계와 의미 영역을 식별하는 데 필요한 공간 정보를 충분히 보존하면서 픽셀 수준의 예측을 생성하는 것을 목표로 한다. 그러나 이 문제에 접근하는 아키텍처 전략은 서로 다르다. SegNet은 인코더에서 보존한 풀링 인덱스(Pooling Indices)를 활용한 효율적인 공간 복원에 중점을 두는 반면, DeepLab은 확장 합성곱(Dilated Convolution)과 다중 스케일 특징 추출(Multiscale Feature Extraction)을 통해 문맥적 이해를 확장하는 데 초점을 맞춘다.

시맨틱 분할(Semantic Segmentation)은 입력 이미지의 모든 픽셀에 의미 범주를 할당해야 하는 작업이다. 이미지 전체의 범주를 예측하는 이미지 분류(Image Classification)와 달리, 이미지 분할은 객체, 표면 및 배경 영역 사이의 공간적 관계를 유지해야 한다. 이러한 요구사항은 기존 CNN이 점점 더 추상적인 특징을 추출하기 위해 공간 해상도를 점진적으로 감소시키기 때문에 근본적인 아키텍처 과제를 발생시킨다. SegNet과 DeepLab은 의미적 이해, 위치 추정 정확도 및 계산 효율성 사이의 균형을 유지하기 위해 서로 다른 메커니즘을 도입했다.

SegNet은 자율주행(Autonomous Driving) 및 도시 장면 분석(Urban Scene Analysis)과 같은 응용 분야를 중심으로 픽셀 수준의 장면 이해(Scene Understanding)를 위해 설계되었다. 이 아키텍처는 인코더-디코더 구조(Encoder-Decoder Architecture)를 따르며, 인코더는 계층적인 특징을 추출하고 디코더는 공간적으로 세밀한 분할 맵을 복원한다. SegNet의 가장 중요한 특징은 최대 풀링(Max Pooling) 과정에서 기록한 풀링 인덱스를 사용하는 것이다. 이러한 인덱스는 최대 활성화 값의 위치에 관한 정보를 제공하며, 인코더의 모든 활성화 값을 저장하지 않고도 디코더가 고해상도 특징 맵을 복원할 수 있도록 지원한다.

SegNet의 인코더는 일반적으로 VGG16의 합성곱 단계(Convolutional Stage)를 기반으로 구성된다. 여러 합성곱 계층이 연속적인 블록으로 구성되며, 배치 정규화(Batch Normalization)와 비선형 활성화 함수(Nonlinear Activation Function)가 함께 사용된다. 최대 풀링 연산은 특징 맵의 공간적 차원을 줄이면서 유효 수용 영역(Effective Receptive Field)을 확대한다. 네트워크가 깊어질수록 입력 장면에 대한 추상화된 표현을 포착한다. 이렇게 생성된 특징은 도로, 차량, 보행자, 건물 및 기타 장면 구성 요소를 분류하는 데 필요한 의미 정보를 포함한다.

최대 풀링 과정에서는 각 국소 영역의 활성화 값 중 최댓값만 선택한다. SegNet은 풀링된 특징 맵을 생성하는 동시에 각 풀링 영역에서 최댓값이 위치한 지점을 기록한다. 이렇게 기록된 위치를 풀링 인덱스(Pooling Indices)라고 한다. SegNet은 인코더의 모든 고해상도 특징 활성화 값을 보존하는 대신 이러한 인덱스를 저장하고 디코딩 과정에서 활용한다. 이러한 설계는 인코더에서 디코더로 공간 정보를 전달하는 데 필요한 메모리를 줄여준다.

디코더는 저장된 풀링 인덱스를 사용하여 비선형 업샘플링(Non-linear Upsampling)을 수행하고 공간 해상도를 복원한다. 각 디코더 단계는 대응하는 인코더의 풀링 인덱스가 지정하는 위치에 저해상도 특징 맵의 활성화 값을 배치하여 공간적 크기를 확장한다. 활성화 값이 배치되지 않는 위치는 0으로 초기화된다. 이러한 연산은 희소한 업샘플링 특징 맵(Sparse Upsampled Feature Map)을 생성하며, 이후 합성곱 계층에서 추가적으로 처리된다. 여러 디코딩 단계를 반복하면서 네트워크는 원본 이미지에 해당하는 공간적 차원을 점진적으로 복원하고 최종 분할 맵을 생성한다.

풀링 인덱스를 사용하는 방식은 학습 가능한 전치 합성곱(Transposed Convolution)을 주로 사용하는 아키텍처와 SegNet을 구분하는 특징이다. SegNet은 최대 활성화 값의 정확한 공간적 위치를 인코더에서 이미 기록했기 때문에 디코더에서 해당 위치를 다시 학습할 필요가 없다. 따라서 공간 구조를 복원하기 위한 비교적 메모리 효율적인 메커니즘을 사용한다. 그러나 복원된 특징 맵은 초기 단계에서 희소한 활성화 패턴을 포함할 수 있으므로, 의미 있는 조밀한 표현을 생성하기 위해 추가적인 합성곱 처리가 필요하다.

SegNet은 일반적으로 디코더에서 합성곱 계층을 사용하여 업샘플링된 특징 맵을 점진적으로 정제된 표현으로 변환한다. 배치 정규화와 비선형 활성화 함수는 안정적인 특징 처리를 지원한다. 최종 디코더 출력은 일반적으로 픽셀 단위 분류 계층을 통해 클래스별 점수 맵(Class-specific Score Map)으로 변환된다. 소프트맥스 함수(Softmax Function)는 이러한 점수를 클래스 확률로 변환하여 네트워크가 각 픽셀에 의미 범주를 할당할 수 있도록 한다.

SegNet의 중요한 장점 중 하나는 추론 과정에서 상대적으로 효율적인 메모리 사용량을 제공한다는 것이다. 기존 인코더-디코더 아키텍처는 여러 인코더 단계의 특징 맵을 디코더의 특징과 직접 연결하기 위해 대규모 특징 맵을 보존해야 할 수 있다. 반면 SegNet은 완전한 특징 맵을 저장하는 대신 일반적으로 더 적은 메모리를 요구하는 풀링 인덱스를 저장한다. 이러한 특성은 임베디드 플랫폼(Embedded Platform)과 실시간 시각 인식 시스템(Real-time Visual Perception System)처럼 메모리 용량이 제한된 환경에서 유용하다.

그러나 풀링 인덱스는 원래 특징 맵의 전체 공간 정보가 아니라 최대 활성화 값의 위치만 보존한다. 따라서 인코딩 과정에서 일부 세밀한 정보가 손실될 수 있으며, 이러한 정보는 디코딩 과정에서도 완전히 복원되지 않을 수 있다. 이러한 한계는 가느다란 구조, 작은 객체 및 정밀한 객체 경계를 분할할 때 정확도에 영향을 줄 수 있다. 이후 합성곱 계층이 복원된 특징을 정제하더라도 다운샘플링 과정에서 완전히 제거된 정보를 다시 복구할 수는 없다.

SegNet은 계산 효율성과 구조화된 공간 예측이 중요한 장면 이해 작업에 특히 적합하다. 자율주행에서는 도로 표면, 보도, 건물, 차량 및 보행자를 구분할 수 있다. 로보틱스에서도 유사한 분할 결과를 활용하여 경로 계획, 장애물 식별 및 환경 영역 분류를 지원할 수 있다. SegNet의 아키텍처는 특징 추출, 공간 복원 및 메모리 요구사항 사이에서 실용적인 균형을 제공하지만, 실제 배포 환경에 필요한 성능은 별도로 평가해야 한다.

DeepLab은 CNN 기반 시맨틱 분할 분야에서 또 다른 중요한 발전을 나타낸다. DeepLab은 풀링 인덱스에 주로 의존하는 대신 수용 영역을 확장하고 여러 스케일의 문맥 정보를 포착하면서 공간 해상도를 보존하는 데 중점을 둔다. 이를 위해 추가적인 다운샘플링 없이 특징을 추출할 수 있는 핵심 메커니즘으로 확장 합성곱(Dilated Convolution)을 도입했다. 이러한 접근 방식은 상대적으로 세밀한 공간 표현을 유지하면서 더 넓은 문맥 정보를 포착할 수 있도록 한다.

일반적인 합성곱(Standard Convolution)은 연속적인 샘플링 위치를 사용하여 인접한 입력 영역에 필터를 적용한다. 확장 합성곱은 필터 요소 사이에 간격을 두어 필터 파라미터 수를 비례적으로 증가시키지 않으면서 수용 영역을 효과적으로 확대한다. 확장률(Dilation Rate)은 샘플링 위치 사이의 간격을 결정한다. 예를 들어 확장률을 높이면 동일한 수의 학습 가중치를 유지하면서 작은 합성곱 커널이 입력 특징 맵의 더 넓은 영역을 포함할 수 있다.

확장 합성곱의 주요 장점은 특징 맵의 해상도를 반드시 감소시키지 않으면서 문맥적 이해 범위를 확대할 수 있다는 점이다. 기존 CNN 아키텍처에서는 수용 영역을 확대하기 위해 추가적인 풀링이나 스트라이드 합성곱을 사용하는 경우가 많다. 이러한 연산은 공간적 차원을 줄이고 중요한 경계 정보를 제거할 수 있다. 확장 합성곱은 적절한 패딩을 적용하여 기존 특징 맵의 차원을 유지하면서 유효 필터 범위를 확대하는 대안적인 방법을 제공한다.

DeepLab은 이러한 메커니즘을 활용하여 공간적 정밀도와 문맥 정보 사이의 상충 관계를 해결한다. 분할 네트워크는 영역의 의미를 인식하는 동시에 정확한 공간적 범위를 결정해야 한다. 수용 영역이 작으면 시각적으로 유사한 객체를 구분하기 위한 문맥 정보가 부족할 수 있으며, 과도한 다운샘플링은 정확한 경계 복원을 어렵게 만들 수 있다. 확장 합성곱은 동일한 수준의 공간 축소를 요구하지 않으면서 더 넓은 이미지 영역으로부터 정보를 포착할 수 있도록 한다.

DeepLab의 중요한 구성 요소는 아트러스 공간 피라미드 풀링(Atrous Spatial Pyramid Pooling, ASPP)이다. ASPP는 서로 다른 확장률을 사용하는 여러 개의 병렬 합성곱 연산을 동일한 입력 특징 표현에 적용한다. 각 분기는 서로 다른 공간적 스케일의 문맥 정보를 추출한다. 이렇게 생성된 특징 맵을 결합하면 국소적인 구조와 더 넓은 문맥 영역의 정보를 모두 포함하는 표현을 구성할 수 있다.

ASPP는 실제 이미지에서 객체의 크기가 상당히 다양할 수 있기 때문에 특히 유용하다. 하나의 분할 모델은 동일한 장면에서 멀리 떨어진 작은 보행자, 중간 크기의 차량 및 대형 건물을 모두 식별해야 할 수 있다. 단일 수용 영역을 사용하는 합성곱은 이러한 모든 구조를 효과적으로 포착하지 못할 수 있다. 여러 확장률로 특징을 처리하면 ASPP는 서로 다른 공간적 스케일의 객체와 영역을 표현할 수 있다.

ASPP의 각 분기에서 생성된 출력 특징은 일반적으로 채널 차원을 따라 연결(Concatenation)한 후 추가적인 합성곱 계층으로 처리한다. 일부 구현에서는 전역 문맥 정보를 도입하기 위해 이미지 수준 풀링(Image-level Pooling) 분기도 포함한다. 이 분기는 전체 공간 영역에 걸쳐 특징 표현을 요약하여 상호 보완적인 전역 설명을 제공한다. 국소 정보, 다중 스케일 정보 및 전역 정보를 결합하면 복잡한 장면을 해석하는 네트워크의 능력을 향상시킬 수 있다.

초기 DeepLab 아키텍처는 여러 중요한 버전을 거치면서 발전했다. 초기 DeepLab 모델은 확장 합성곱과 완전 연결 조건부 랜덤 필드(Fully Connected Conditional Random Field)를 도입하여 분할 품질을 향상시켰다. DeepLabv2는 ASPP를 통해 다중 스케일 특징 추출을 확장했으며, DeepLabv3는 ASPP 구조를 개선하고 이미지 수준의 문맥 정보 활용을 강화했다. DeepLabv3+는 아트러스 합성곱과 공간적 특징 재구성의 장점을 결합한 인코더-디코더 구조를 도입했다.

조건부 랜덤 필드(Conditional Random Fields, CRFs)는 초기 DeepLab 시스템에서 분할 경계를 정제하기 위한 후처리(Post-processing) 메커니즘으로 사용되었다. CRF는 네트워크의 클래스 예측 결과와 인접 픽셀 사이의 관계를 함께 고려한다. 시각적 특성이 유사하고 공간적으로 가까운 픽셀에는 일관된 레이블을 할당하도록 유도할 수 있으며, 이미지의 강한 경계는 서로 다른 의미 영역을 구분하는 데 활용될 수 있다. 이러한 과정은 객체 경계의 정렬 정확도를 향상시킬 수 있지만 추가적인 계산 비용이 발생한다.

DeepLabv3+는 초기 네트워크 단계의 저수준 특징(Low-level Feature)을 활용하여 분할 경계를 정제하는 디코더를 통합한다. 인코더는 확장 합성곱과 ASPP를 사용하여 고수준의 문맥 정보를 추출한다. 디코더는 공간적 정렬과 채널 축소를 적절하게 수행한 후 이러한 특징을 더 높은 해상도의 저수준 표현과 결합한다. 추가적인 합성곱 처리를 통해 더욱 정밀한 분할 예측을 생성한다. 이러한 설계는 DeepLabv3의 문맥적 장점을 유지하면서 객체 경계의 위치 추정 성능을 향상시킨다.

DeepLab에 사용되는 백본(Backbone)은 구현 방식과 계산 요구사항에 따라 달라질 수 있다. 일반적인 선택으로는 ResNet과 Xception 기반 아키텍처가 있다. 이러한 백본은 계층적인 시각적 특징을 추출하며, DeepLab 구성 요소는 다중 스케일 문맥 처리와 공간 복원을 수행한다. 백본의 선택은 모델 용량(Model Capacity), 계산 비용, 추론 지연 시간(Inference Latency) 및 분할 정확도에 영향을 준다. 엣지 하드웨어(Edge Hardware)에서 효율적인 처리가 필요한 경우에는 경량 백본을 고려할 수 있다.

SegNet과 DeepLab의 차이는 주로 각 아키텍처가 공간 정보를 보존하고 복원하는 방식과 관련되어 있다. SegNet은 최대 풀링 인덱스를 기록하고 이를 사용하여 디코더의 업샘플링을 제어한다. 반면 DeepLab은 확장 합성곱을 통해 문맥적 처리 범위를 확대하고 ASPP를 통해 다중 스케일 정보를 결합한다. 따라서 SegNet은 인코더의 풀링 정보를 기반으로 한 메모리 효율적인 복원에 중점을 두는 반면, DeepLab은 문맥적 특징 추출과 다중 스케일 의미 이해에 중점을 둔다.

두 아키텍처 모두 픽셀 수준의 정답 분할 마스크가 포함된 이미지를 사용하여 학습한다. 학습 과정에서 네트워크는 클래스 점수 맵을 생성하고 이를 어노테이션된 레이블과 비교한다. 다중 클래스 시맨틱 분할에서는 범주형 교차 엔트로피(Categorical Cross-Entropy)가 일반적으로 사용된다. 손실은 유효한 픽셀 전체에 걸쳐 계산되며 역전파를 통해 네트워크에 전달된다. 신뢰성 있는 분할 결과를 얻으려면 클래스 불균형, 무시 레이블(Ignored Label) 및 어려운 경계 영역을 적절하게 처리하는 것이 중요하다.

데이터 준비는 SegNet과 DeepLab 모두의 성능에 상당한 영향을 미친다. 크기 조정, 크롭, 회전 및 기타 증강 연산을 수행하는 동안 학습 이미지와 마스크의 공간적 정렬을 유지해야 한다. 범주형 분할 마스크의 크기를 조정할 때는 유효하지 않은 클래스 식별자가 생성되는 것을 방지하기 위해 일반적으로 최근접 이웃 보간(Nearest-Neighbor Interpolation)을 사용해야 한다. 또한 데이터셋에는 일반화 성능을 확보할 수 있도록 조명, 객체 크기, 배경 외형 및 환경 조건의 충분한 변화가 포함되어야 한다.

이미지 분할 평가는 일반적으로 픽셀 정확도(Pixel Accuracy), 교집합 대비 합집합(Intersection over Union, IoU), 평균 교집합 대비 합집합(Mean Intersection over Union, mIoU) 및 Dice 계수(Dice Coefficient)를 사용한다. 픽셀 정확도는 올바르게 분류된 픽셀의 비율을 측정하며, IoU는 예측 영역과 정답 영역 사이의 중첩 정도를 측정한다. 평균 IoU는 클래스 수준의 평균을 제공하여 범주별 성능 차이를 파악할 수 있도록 한다. 산업 및 로보틱스 응용에서는 작은 객체에 대한 정확도, 경계 품질, 거짓 양성 영역(False-positive Region) 및 객체를 놓쳤을 때 발생하는 결과도 함께 고려해야 한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 SegNet과 DeepLab은 제품, 표면, 제조 영역 및 결함의 분할을 지원할 수 있다. SegNet은 메모리 효율성이 중요한 제약 조건이며 대상 영역의 공간적 특성이 비교적 안정적인 경우 적합할 수 있다. DeepLab은 객체의 크기 변화가 크거나 더 넓은 문맥적 이해가 필요한 경우 유리할 수 있다. 예를 들어 작은 균열과 넓은 손상 영역을 동시에 식별해야 하는 작업에서는 ASPP가 제공하는 다중 스케일 특징 추출이 도움이 될 수 있다.

로봇 인식(Robotic Perception)에서 두 아키텍처는 모두 환경에 대한 의미적 표현을 생성할 수 있다. SegNet은 도로 표면, 장애물 및 장면 영역을 효율적으로 분류하는 데 활용할 수 있으며, DeepLab은 서로 다른 거리와 크기에 존재하는 객체가 포함된 복잡한 환경에서 더 강력한 문맥적 이해를 제공할 수 있다. 분할 결과를 깊이 측정값, 카메라 보정 및 기하학적 처리와 결합하면 3차원 장면 해석과 환경 인식 기반 계획(Environment-aware Planning)을 지원할 수 있다.

엣지 장치(Edge Device)에 배포할 때는 추가적인 엔지니어링 요소를 고려해야 한다. SegNet의 풀링 인덱스 메커니즘은 인코더와 디코더 사이의 특징 정보 전달에 필요한 메모리를 줄일 수 있지만, DeepLab의 ASPP와 다중 스케일 처리는 추가적인 계산을 요구할 수 있다. 실제 성능은 선택한 백본, 입력 해상도, 채널 차원, 수치 정밀도 및 하드웨어 가속에 따라 달라진다. 따라서 모델 평가는 분할 정확도뿐만 아니라 추론 지연 시간, 처리량, 메모리 사용량 및 전력 요구사항도 포함해야 한다.

현대적인 최적화 기술은 두 아키텍처의 배포 효율성을 향상시킬 수 있다. 혼합 정밀도 추론(Mixed-precision Inference)은 메모리 사용량을 줄이고 호환되는 하드웨어 연산을 가속할 수 있다. 양자화(Quantization)는 모델 가중치와 활성화 값을 더 낮은 정밀도의 수치 표현으로 변환하여 추론 효율성을 향상시킬 수 있다. ONNX 내보내기(ONNX Export)와 TensorRT 최적화는 호환되는 NVIDIA 플랫폼에서 추론 속도를 추가로 개선할 수 있다. 그러나 모든 최적화 과정에서는 분할 경계와 작은 객체에 대한 인식 정확도가 충분히 유지되는지 검증해야 한다.

SegNet과 DeepLab은 CNN 기반 시맨틱 분할을 위한 상호 보완적인 두 가지 접근 방식을 보여준다. SegNet은 기록된 풀링 인덱스를 사용하여 공간 특징 맵을 효율적으로 복원하는 반면, DeepLab은 확장 합성곱과 다중 스케일 문맥 처리를 활용하여 서로 다른 객체 크기에 대한 의미적 이해를 향상시킨다. 두 아키텍처 모두 완전 합성곱 네트워크(Fully Convolutional Networks, FCN)에서 확립된 원리를 확장하며, 조밀한 시각적 예측을 위한 중요한 설계 대안을 제공한다.

이러한 아키텍처를 이해하면 응용 분야의 요구사항에 따라 적절한 분할 모델을 선택할 수 있는 기반을 마련할 수 있다. 메모리 효율성과 구조화된 장면 복원을 우선시하는 시스템은 SegNet의 이점을 얻을 수 있으며, 다중 스케일 문맥 이해와 향상된 공간 표현이 필요한 응용 분야에서는 DeepLab이 더 적합할 수 있다. 이러한 아키텍처 원리는 산업 검사, 자율 시스템, 로보틱스 및 피지컬 AI(Physical AI) 분야에서도 여전히 중요하다. 이들 분야에서 정확한 픽셀 수준의 인식은 측정, 내비게이션, 조작 및 지능적인 의사결정을 위한 핵심적인 기반이 된다.

## 11.04 Instance and Panoptic Segmentation

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Instance segmentation and panoptic segmentation represent advanced approaches to visual scene understanding that extend conventional semantic segmentation. While semantic segmentation assigns a category to every pixel, it does not distinguish between separate objects belonging to the same category. Instance segmentation addresses this limitation by identifying individual object instances and generating a separate segmentation mask for each one. Panoptic segmentation further extends this capability by combining instance-level object recognition with semantic labeling of background and environmental regions.

The distinction between semantic, instance, and panoptic segmentation is fundamental to understanding modern computer vision systems. Semantic segmentation focuses on what category each pixel belongs to, regardless of individual object identity. Instance segmentation determines both the category and the identity of individual countable objects. Panoptic segmentation combines these two perspectives to provide a complete pixel-level interpretation of the scene, including both individual objects and continuous background regions.

In semantic segmentation, all pixels belonging to the same category receive an identical class label. For example, when an image contains several cars, every pixel associated with those cars is classified as the vehicle category. The model does not distinguish one car from another. Although this representation is sufficient for understanding the general distribution of objects and environmental regions, it cannot directly support tasks that require individual object counting, tracking, or manipulation.

Instance segmentation introduces an additional object identity dimension. Each detected object receives a category label and a unique instance identifier, together with a pixel-level mask describing its spatial extent. If an image contains multiple vehicles, each vehicle receives a separate mask even though all vehicles share the same semantic category. This representation provides more detailed information about object boundaries, individual identities, and spatial relationships between neighboring objects.

Instance segmentation is particularly important when objects overlap, touch one another, or appear in densely populated environments. A conventional object detector may identify several bounding boxes, but these rectangular regions often contain substantial background information. Instance segmentation provides more precise object boundaries, allowing downstream systems to distinguish the actual object regions. This capability is valuable in industrial inspection, warehouse automation, robotic manipulation, biological image analysis, and autonomous navigation.

A typical instance segmentation system combines object detection and pixel-level mask prediction. The detection component identifies candidate objects, estimates their bounding boxes, and predicts their semantic categories. The segmentation component then generates a separate mask for each detected instance. The final output contains object locations, class information, confidence scores, and individual masks. These components can be implemented through a unified neural network or through multiple connected processing stages.

Mask R-CNN is one of the most influential architectures for instance segmentation. It extends Faster R-CNN by adding a parallel mask prediction branch to the existing object detection framework. Faster R-CNN provides candidate regions through a Region Proposal Network and performs object classification and bounding box regression. Mask R-CNN adds a dedicated convolutional branch that predicts a binary segmentation mask for each detected object region.

Mask R-CNN uses a backbone network to extract visual features from the input image. Common backbones include ResNet and ResNeXt, often combined with a Feature Pyramid Network. The extracted features are processed by the Region Proposal Network, which generates candidate object regions. These proposals are then converted into fixed-size feature representations through RoIAlign, allowing the network to perform classification, bounding box refinement, and mask prediction.

RoIAlign is an important improvement over the earlier RoIPool operation. RoIPool quantizes region boundaries and spatial coordinates into discrete feature map positions, which can introduce alignment errors. These errors are particularly problematic for pixel-level mask prediction because accurate spatial correspondence is essential. RoIAlign uses interpolation to preserve more precise spatial alignment between the original image regions and their extracted feature representations.

The mask prediction branch in Mask R-CNN generates a separate spatial mask for each candidate object. For an object with multiple possible semantic classes, the network predicts class-specific masks and selects the mask associated with the predicted category. The mask branch generally operates independently from the classification branch, allowing the model to learn pixel-level object boundaries without forcing the mask representation to perform classification directly.

During training, Mask R-CNN combines several loss components. Classification loss measures the accuracy of object category predictions, while bounding box regression loss evaluates the quality of predicted object locations. Mask loss measures the difference between predicted instance masks and ground truth masks. These objectives are optimized together through backpropagation, allowing the network to learn object recognition, localization, and segmentation within a unified framework.

Another important approach is YOLACT, which emphasizes real-time instance segmentation. Rather than generating a completely independent mask representation for every detected object, YOLACT predicts a set of shared prototype masks and combines them using instance-specific coefficients. This approach reduces computational requirements and supports faster inference. It demonstrates how instance segmentation can be optimized for applications that require both pixel-level object separation and low processing latency.

Other instance segmentation architectures include SOLO, SOLOv2, and CondInst. SOLO approaches segmentation through spatially organized instance prediction, associating object masks with locations in a grid-like representation. SOLOv2 improves the framework through more efficient mask generation and dynamic convolution mechanisms. CondInst uses conditional convolution to generate instance-specific mask predictions based on object-level representations. These architectures illustrate different strategies for balancing mask quality, model complexity, and inference speed.

Panoptic segmentation extends instance segmentation by providing a unified representation of all image pixels. It combines the identification of individual objects with semantic labeling of non-instance regions. In this framework, image categories are divided into two conceptual groups known as things and stuff. Things represent countable object instances, such as cars, pedestrians, bicycles, and animals. Stuff represents amorphous or continuous regions, such as roads, sky, vegetation, and buildings.

The distinction between things and stuff is important because not all semantic regions require individual object identities. A road may extend across a large portion of an image, and assigning separate instance identifiers to every connected road region is generally unnecessary. In contrast, individual vehicles and pedestrians must be distinguished because they represent separate physical entities. Panoptic segmentation handles both requirements within a single prediction framework.

A panoptic segmentation output assigns every valid pixel a semantic category and an instance identity when the category represents a thing. Pixels belonging to stuff categories receive semantic labels without separate instance identifiers. The resulting representation provides a complete interpretation of the image without leaving valid pixels unclassified. This makes panoptic segmentation particularly useful for systems that require both environmental understanding and individual object awareness.

Panoptic Feature Pyramid Networks, commonly known as Panoptic FPN, provide an important architecture for panoptic segmentation. They extend the Feature Pyramid Network framework by combining semantic segmentation and instance segmentation branches. The shared backbone extracts multiscale visual features, while the instance branch predicts object masks and the semantic branch generates dense category maps. Their outputs are subsequently combined into a unified panoptic prediction.

Panoptic FPN benefits from shared feature extraction because both semantic and instance segmentation require substantial visual information. The semantic branch focuses on dense pixel classification across the image, while the instance branch concentrates on identifying and separating individual objects. Sharing the backbone reduces duplicated feature extraction and allows both tasks to benefit from common visual representations. However, the two branches still require appropriate coordination to produce consistent final predictions.

Another influential architecture is Panoptic-DeepLab. It approaches panoptic segmentation through dense prediction rather than relying primarily on region proposals. The architecture typically uses a semantic segmentation branch, an instance center prediction branch, and an instance offset prediction branch. The semantic branch classifies pixels, while the center and offset branches identify individual object instances by locating object centers and associating pixels with those centers.

In Panoptic-DeepLab, instance center prediction identifies the approximate center of each countable object. The offset prediction branch estimates the displacement from each object pixel to its corresponding instance center. Pixels assigned to the same center can then be grouped into an individual instance. This approach allows the model to construct instance masks using dense spatial predictions, providing an alternative to conventional bounding-box-based instance segmentation.

The design of instance and panoptic segmentation systems requires careful consideration of overlapping objects and ambiguous boundaries. When two objects touch or partially overlap, the model must determine which pixels belong to each instance. Occlusion creates additional challenges because some portions of an object may be hidden behind another object. The model must infer object boundaries from visible evidence and learned contextual representations rather than relying exclusively on complete visual contours.

Instance separation is also affected by object scale and spatial density. Small objects may occupy only a few pixels, making accurate mask generation difficult. Closely packed objects may produce overlapping candidate regions or ambiguous boundaries. Multiscale feature extraction, high-resolution feature maps, and effective feature fusion can improve recognition under these conditions. However, increasing spatial resolution and model capacity also increases computational and memory requirements.

Training instance segmentation models requires datasets containing object categories, bounding boxes, and individual instance masks. Popular datasets such as COCO provide annotations for multiple object categories and support both instance and panoptic segmentation research. Instance annotations must distinguish separate objects even when they belong to the same category. Annotation consistency is particularly important for crowded scenes, partially occluded objects, and objects with irregular boundaries.

Panoptic segmentation datasets require additional semantic annotations for stuff categories. Every valid pixel must be assigned a semantic category, while countable objects must also receive separate instance identities. This creates a more comprehensive annotation requirement than conventional semantic segmentation. Dataset preparation must establish consistent category definitions, instance identifiers, and rules for handling overlapping regions and unlabeled pixels.

Data augmentation is important for improving the generalization of instance and panoptic segmentation models. Geometric transformations such as resizing, cropping, rotation, and horizontal flipping must preserve the correspondence between images and all associated annotations. Bounding boxes, instance masks, semantic masks, and object identities must remain consistent after transformation. Photometric augmentation can introduce variations in brightness, contrast, and color to improve robustness under different imaging conditions.

Instance segmentation training commonly uses a combination of classification, localization, and mask prediction losses. Classification objectives encourage correct object category predictions, bounding box regression objectives improve localization, and mask losses optimize pixel-level object separation. Panoptic segmentation additionally requires semantic segmentation objectives for stuff categories. The combined training process must balance the contributions of different tasks so that improvements in one branch do not significantly degrade another.

Evaluation of instance segmentation commonly uses Average Precision for masks, often referred to as mask AP. This metric evaluates predicted instance masks at different Intersection over Union thresholds and considers confidence-based ranking. Bounding box AP may also be reported to measure object detection performance. Evaluating both metrics provides insight into whether errors arise from object localization, category prediction, or mask boundary estimation.

Panoptic segmentation introduces a dedicated evaluation metric known as Panoptic Quality, commonly abbreviated as PQ. PQ combines recognition quality and segmentation quality. Recognition quality measures how effectively the model identifies and matches object instances, while segmentation quality measures the spatial overlap between matched predicted and ground truth regions. This metric provides a unified evaluation of object recognition and pixel-level segmentation performance.

The recognition component of PQ considers correctly matched predicted segments and penalizes unmatched predictions and missed ground truth regions. The segmentation component measures the average IoU of correctly matched segments. PQ therefore captures both the ability to identify the correct semantic regions and the ability to reproduce their spatial boundaries. Separate analysis of thing and stuff categories can provide additional information about model strengths and weaknesses.

Instance segmentation has important applications in industrial automation. In manufacturing environments, systems may need to identify individual products moving along a conveyor, separate overlapping components, or measure defects on each product independently. Semantic segmentation can identify the general product category, but instance segmentation distinguishes individual products and generates separate masks. This enables object counting, per-product inspection, tracking, and precise measurement of irregular surface regions.

In robotic manipulation, instance segmentation provides information needed to separate target objects from surrounding clutter. A robot may encounter several objects of the same category arranged closely together or partially overlapping. Individual masks allow the perception system to estimate the visible boundaries of each object and select a specific manipulation target. When combined with depth measurements and geometric reconstruction, these masks can support grasp point estimation and collision-aware manipulation planning.

Panoptic segmentation is particularly valuable for autonomous vehicles and mobile robots because they must understand both individual objects and continuous environmental regions. A vehicle must distinguish individual pedestrians, cars, and bicycles while also identifying roads, sidewalks, and vegetation. Instance-level information supports object tracking and collision avoidance, while stuff-level semantic information supports traversability estimation and navigation. Panoptic segmentation provides these complementary representations within a unified scene understanding framework.

In Physical AI systems, instance and panoptic segmentation can serve as an intermediate representation connecting visual perception with planning and action. Individual object masks can support manipulation, object tracking, and interaction planning. Semantic environmental regions can support navigation, terrain interpretation, and operational boundary recognition. When these representations are integrated with depth sensing, localization, and motion estimation, they contribute to a more complete understanding of the physical environment.

Deployment introduces important trade-offs between segmentation quality, inference speed, and computational resource requirements. Mask R-CNN can provide accurate instance masks but may require substantial processing time and memory. Real-time architectures such as YOLACT may offer better throughput under constrained hardware conditions. Panoptic systems must additionally coordinate semantic and instance predictions, increasing the complexity of post-processing and output integration.

Edge deployment may require lightweight backbones, reduced input resolution, mixed-precision inference, quantization, and optimized runtime engines. NVIDIA TensorRT and ONNX-based workflows can support efficient execution on compatible hardware. However, optimization must preserve small-object recognition, boundary accuracy, and instance separation. In robotics and industrial systems, an apparently small reduction in segmentation quality can affect downstream measurements, grasp planning, or safety-related decisions.

The selection between semantic, instance, and panoptic segmentation should be determined by the information required by the application. Semantic segmentation is appropriate when the primary objective is to classify environmental regions. Instance segmentation is more suitable when individual objects must be distinguished, counted, tracked, or manipulated. Panoptic segmentation is appropriate when a system requires both individual object identities and a complete semantic representation of the surrounding environment.

Instance and panoptic segmentation represent important advances in the evolution of CNN-based visual perception. Instance segmentation extends pixel-level classification by introducing individual object identities and separate masks. Panoptic segmentation unifies this object-level representation with semantic labeling of continuous environmental regions. Together, these approaches provide a more comprehensive understanding of complex visual scenes and establish an important foundation for advanced computer vision, industrial automation, robotics, autonomous systems, and Physical AI.

인스턴스 분할(Instance Segmentation)과 파놉틱 분할(Panoptic Segmentation)은 기존 시맨틱 분할(Semantic Segmentation)을 확장한 고급 시각 장면 이해(Visual Scene Understanding) 기술이다. 시맨틱 분할은 모든 픽셀에 범주를 할당하지만, 동일한 범주에 속하는 개별 객체를 구분하지는 못한다. 인스턴스 분할은 이러한 한계를 해결하기 위해 개별 객체 인스턴스를 식별하고 각각에 대해 별도의 분할 마스크를 생성한다. 파놉틱 분할은 이러한 기능을 더욱 확장하여 인스턴스 수준의 객체 인식과 배경 및 환경 영역의 시맨틱 레이블링을 결합한다.

시맨틱 분할, 인스턴스 분할 및 파놉틱 분할의 차이를 이해하는 것은 현대 컴퓨터 비전 시스템을 이해하는 데 기본이 된다. 시맨틱 분할은 개별 객체의 정체와 관계없이 각 픽셀이 어떤 범주에 속하는지에 중점을 둔다. 인스턴스 분할은 범주뿐만 아니라 개별 객체의 정체까지 식별한다. 파놉틱 분할은 이 두 가지 관점을 결합하여 개별 객체와 연속적인 배경 영역을 모두 포함하는 완전한 픽셀 수준의 장면 해석을 제공한다.

시맨틱 분할에서는 동일한 범주에 속하는 모든 픽셀에 동일한 클래스 레이블을 할당한다. 예를 들어 하나의 이미지에 여러 대의 자동차가 포함되어 있으면 해당 자동차에 속하는 모든 픽셀은 차량(Vehicle) 범주로 분류된다. 모델은 각 자동차를 서로 구분하지 않는다. 이러한 표현은 객체와 환경 영역의 전반적인 분포를 이해하는 데는 충분하지만, 개별 객체의 계수, 추적 또는 조작이 필요한 작업을 직접 지원할 수는 없다.

인스턴스 분할은 여기에 추가적인 객체 정체성(Object Identity) 차원을 도입한다. 탐지된 각 객체에는 범주 레이블과 고유한 인스턴스 식별자(Instance Identifier)가 부여되며, 객체의 공간적 범위를 설명하는 픽셀 수준의 마스크가 함께 생성된다. 이미지에 여러 대의 차량이 포함되어 있다면 모든 차량은 동일한 의미 범주를 공유하더라도 각각 별도의 마스크를 부여받는다. 이러한 표현은 객체 경계, 개별 정체성 및 인접 객체 사이의 공간적 관계에 대한 더욱 상세한 정보를 제공한다.

인스턴스 분할은 객체가 서로 겹치거나 접촉하거나 밀집된 환경에 나타나는 경우 특히 중요하다. 일반적인 객체 탐지(Object Detection)는 여러 개의 경계 상자(Bounding Box)를 식별할 수 있지만, 이러한 직사각형 영역에는 상당한 배경 정보가 포함되는 경우가 많다. 인스턴스 분할은 더욱 정밀한 객체 경계를 제공하여 후속 시스템이 실제 객체 영역을 구분할 수 있도록 한다. 이러한 기능은 산업 검사, 창고 자동화, 로봇 조작, 생물학적 이미지 분석 및 자율주행 분야에서 유용하다.

일반적인 인스턴스 분할 시스템은 객체 탐지와 픽셀 수준의 마스크 예측을 결합한다. 탐지 구성 요소는 후보 객체를 식별하고 경계 상자를 추정하며 의미 범주를 예측한다. 분할 구성 요소는 탐지된 각 인스턴스에 대해 별도의 마스크를 생성한다. 최종 출력에는 객체 위치, 클래스 정보, 신뢰도 점수 및 개별 마스크가 포함된다. 이러한 구성 요소는 하나의 통합 신경망으로 구현하거나 여러 개의 연결된 처리 단계로 구성할 수 있다.

Mask R-CNN은 인스턴스 분할 분야에서 가장 영향력 있는 아키텍처 중 하나이다. 기존 객체 탐지 프레임워크에 병렬 마스크 예측 분기를 추가하여 Faster R-CNN을 확장한 구조이다. Faster R-CNN은 영역 제안 네트워크(Region Proposal Network)를 통해 후보 영역을 생성하고 객체 분류와 경계 상자 회귀(Bounding Box Regression)를 수행한다. Mask R-CNN은 여기에 전용 합성곱 분기를 추가하여 탐지된 각 객체 영역에 대한 이진 분할 마스크를 예측한다.

Mask R-CNN은 백본 네트워크(Backbone Network)를 사용하여 입력 이미지로부터 시각적 특징을 추출한다. 일반적인 백본으로는 ResNet과 ResNeXt가 있으며, 특징 피라미드 네트워크(Feature Pyramid Network, FPN)와 함께 사용되는 경우가 많다. 추출된 특징은 영역 제안 네트워크에서 처리되어 후보 객체 영역을 생성한다. 이후 이러한 후보 영역은 RoIAlign을 통해 고정 크기의 특징 표현으로 변환되며, 이를 바탕으로 분류, 경계 상자 정제 및 마스크 예측을 수행한다.

RoIAlign은 이전의 RoIPool 연산을 개선한 중요한 기술이다. RoIPool은 영역 경계와 공간 좌표를 특징 맵의 이산적인 위치로 양자화(Quantization)하기 때문에 정렬 오류가 발생할 수 있다. 정확한 공간적 대응 관계가 필수적인 픽셀 수준의 마스크 예측에서는 이러한 오류가 특히 문제가 된다. RoIAlign은 보간법(Interpolation)을 사용하여 원본 이미지 영역과 추출된 특징 표현 사이의 공간적 정렬을 더욱 정밀하게 유지한다.

Mask R-CNN의 마스크 예측 분기(Mask Prediction Branch)는 각 후보 객체에 대해 별도의 공간 마스크를 생성한다. 하나의 객체에 여러 가지 의미 클래스가 존재할 수 있는 경우 네트워크는 클래스별 마스크를 예측하고, 예측된 범주에 해당하는 마스크를 선택한다. 마스크 분기는 일반적으로 분류 분기와 독립적으로 작동하므로, 모델이 분류 자체를 직접 수행하도록 강제하지 않으면서 픽셀 수준의 객체 경계를 학습할 수 있다.

학습 과정에서 Mask R-CNN은 여러 손실 구성 요소를 결합한다. 분류 손실(Classification Loss)은 객체 범주 예측의 정확도를 측정하고, 경계 상자 회귀 손실(Bounding Box Regression Loss)은 예측된 객체 위치의 품질을 평가한다. 마스크 손실(Mask Loss)은 예측된 인스턴스 마스크와 정답 마스크 사이의 차이를 측정한다. 이러한 목적 함수는 역전파(Backpropagation)를 통해 함께 최적화되며, 네트워크가 하나의 통합된 프레임워크에서 객체 인식, 위치 추정 및 분할을 학습할 수 있도록 한다.

또 다른 중요한 접근 방식으로는 실시간 인스턴스 분할을 강조하는 YOLACT가 있다. YOLACT는 모든 탐지 객체에 대해 완전히 독립적인 마스크 표현을 생성하는 대신, 공유 프로토타입 마스크(Prototype Mask) 집합을 예측하고 객체별 계수(Instance-specific Coefficient)를 사용하여 이를 결합한다. 이러한 접근 방식은 계산 요구사항을 줄이고 더 빠른 추론을 지원한다. 이는 픽셀 수준의 객체 분리와 낮은 처리 지연 시간이 동시에 필요한 응용 분야에서 인스턴스 분할을 최적화할 수 있음을 보여준다.

다른 인스턴스 분할 아키텍처로는 SOLO, SOLOv2 및 CondInst가 있다. SOLO는 공간적으로 구성된 인스턴스 예측을 통해 분할을 수행하며, 격자 형태의 표현에서 객체 마스크를 특정 위치와 연결한다. SOLOv2는 더욱 효율적인 마스크 생성과 동적 합성곱(Dynamic Convolution) 메커니즘을 통해 기존 프레임워크를 개선한다. CondInst는 객체 수준의 표현을 기반으로 조건부 합성곱(Conditional Convolution)을 사용하여 인스턴스별 마스크 예측을 생성한다. 이러한 아키텍처는 마스크 품질, 모델 복잡도 및 추론 속도 사이의 균형을 유지하기 위한 서로 다른 전략을 보여준다.

파놉틱 분할은 이미지의 모든 픽셀에 대한 통합된 표현을 제공함으로써 인스턴스 분할을 확장한다. 개별 객체의 식별과 인스턴스에 속하지 않는 영역의 시맨틱 레이블링을 결합한다. 이 프레임워크에서는 이미지 범주를 사물(Things)과 배경 요소(Stuff)라는 두 가지 개념적 그룹으로 구분한다. 사물은 자동차, 보행자, 자전거 및 동물과 같이 계수할 수 있는 개별 객체를 나타낸다. 배경 요소는 도로, 하늘, 식생 및 건물과 같이 형태가 불규칙하거나 연속적으로 이어지는 영역을 나타낸다.

사물과 배경 요소의 구분은 모든 의미 영역에 개별 객체의 정체성이 필요한 것은 아니기 때문에 중요하다. 도로는 이미지의 넓은 영역에 걸쳐 연속적으로 존재할 수 있으며, 연결된 도로 영역마다 별도의 인스턴스 식별자를 부여하는 것은 일반적으로 불필요하다. 반면 개별 차량과 보행자는 서로 다른 물리적 개체이므로 구분해야 한다. 파놉틱 분할은 하나의 예측 프레임워크에서 이러한 두 가지 요구사항을 모두 처리한다.

파놉틱 분할의 출력은 모든 유효한 픽셀에 의미 범주를 할당하며, 해당 범주가 사물에 해당하는 경우 인스턴스 정체성도 함께 부여한다. 배경 요소에 속하는 픽셀은 별도의 인스턴스 식별자 없이 의미 레이블만 받는다. 이렇게 생성된 표현은 유효한 픽셀을 분류하지 않은 상태로 남기지 않고 이미지 전체에 대한 완전한 해석을 제공한다. 따라서 파놉틱 분할은 환경 이해와 개별 객체 인식이 모두 필요한 시스템에 특히 유용하다.

파놉틱 피처 피라미드 네트워크(Panoptic Feature Pyramid Network, Panoptic FPN)는 파놉틱 분할을 위한 중요한 아키텍처이다. 이 구조는 특징 피라미드 네트워크 프레임워크를 확장하여 시맨틱 분할 분기와 인스턴스 분할 분기를 결합한다. 공유 백본은 여러 스케일의 시각적 특징을 추출하고, 인스턴스 분기는 객체 마스크를 예측하며, 시맨틱 분기는 조밀한 범주 맵을 생성한다. 이후 두 분기의 출력은 통합된 파놉틱 예측 결과로 결합된다.

Panoptic FPN은 시맨틱 분할과 인스턴스 분할 모두 상당한 시각적 정보를 필요로 하기 때문에 공유 특징 추출을 활용한다는 장점이 있다. 시맨틱 분기는 이미지 전체에 걸쳐 조밀한 픽셀 분류에 집중하고, 인스턴스 분기는 개별 객체를 식별하고 분리하는 데 집중한다. 백본을 공유하면 중복된 특징 추출을 줄이고 두 작업이 공통적인 시각적 표현을 활용할 수 있다. 그러나 일관성 있는 최종 예측 결과를 생성하려면 두 분기 사이의 적절한 조정이 여전히 필요하다.

또 다른 영향력 있는 아키텍처는 Panoptic-DeepLab이다. 이 모델은 주로 영역 제안(Region Proposal)에 의존하는 대신 조밀한 예측(Dense Prediction)을 통해 파놉틱 분할에 접근한다. 일반적으로 시맨틱 분할 분기, 인스턴스 중심점 예측 분기 및 인스턴스 오프셋 예측 분기로 구성된다. 시맨틱 분기는 픽셀을 분류하며, 중심점과 오프셋 분기는 객체 중심점을 찾고 각 픽셀을 해당 중심점과 연결하여 개별 객체 인스턴스를 식별한다.

Panoptic-DeepLab에서 인스턴스 중심점 예측(Instance Center Prediction)은 계수 가능한 각 객체의 대략적인 중심 위치를 식별한다. 오프셋 예측 분기(Offset Prediction Branch)는 각 객체 픽셀에서 해당 인스턴스 중심점까지의 변위(Displacement)를 추정한다. 이후 동일한 중심점에 할당된 픽셀을 하나의 개별 인스턴스로 그룹화할 수 있다. 이러한 접근 방식은 조밀한 공간 예측을 사용하여 인스턴스 마스크를 생성하므로 기존의 경계 상자 기반 인스턴스 분할과 다른 대안을 제공한다.

인스턴스 분할과 파놉틱 분할 시스템을 설계할 때는 객체의 중첩과 모호한 경계를 신중하게 고려해야 한다. 두 객체가 서로 접촉하거나 부분적으로 겹치는 경우 모델은 각 픽셀이 어느 인스턴스에 속하는지 결정해야 한다. 가림(Occlusion)은 객체의 일부가 다른 객체 뒤에 숨겨지기 때문에 추가적인 어려움을 발생시킨다. 모델은 완전한 시각적 윤곽에만 의존하는 것이 아니라 관측 가능한 시각적 증거와 학습된 문맥적 표현을 바탕으로 객체 경계를 추론해야 한다.

인스턴스 분리는 객체의 크기와 공간적 밀도에도 영향을 받는다. 작은 객체는 극히 적은 수의 픽셀만 차지할 수 있으므로 정확한 마스크 생성이 어렵다. 서로 밀집된 객체는 후보 영역이 겹치거나 경계가 모호해질 수 있다. 다중 스케일 특징 추출(Multiscale Feature Extraction), 고해상도 특징 맵 및 효과적인 특징 융합(Feature Fusion)은 이러한 조건에서 인식 성능을 향상시킬 수 있다. 그러나 공간 해상도와 모델 용량을 증가시키면 계산 및 메모리 요구사항도 함께 증가한다.

인스턴스 분할 모델을 학습하려면 객체 범주, 경계 상자 및 개별 인스턴스 마스크가 포함된 데이터셋이 필요하다. COCO와 같은 대표적인 데이터셋은 여러 객체 범주에 대한 어노테이션을 제공하며 인스턴스 분할과 파놉틱 분할 연구를 지원한다. 인스턴스 어노테이션은 동일한 범주에 속하더라도 서로 다른 객체를 구분해야 한다. 특히 객체가 밀집된 장면, 부분적으로 가려진 객체 및 불규칙한 경계를 가진 객체에서는 어노테이션의 일관성이 중요하다.

파놉틱 분할 데이터셋은 배경 요소 범주에 대한 추가적인 시맨틱 어노테이션을 필요로 한다. 모든 유효한 픽셀에는 의미 범주가 할당되어야 하며, 계수 가능한 객체에는 별도의 인스턴스 식별자도 부여해야 한다. 따라서 일반적인 시맨틱 분할보다 더욱 포괄적인 어노테이션 작업이 요구된다. 데이터셋을 준비할 때는 범주 정의, 인스턴스 식별자 및 중첩 영역과 레이블이 지정되지 않은 픽셀을 처리하는 규칙을 일관되게 설정해야 한다.

데이터 증강(Data Augmentation)은 인스턴스 및 파놉틱 분할 모델의 일반화 성능을 향상시키는 데 중요하다. 크기 조정, 크롭, 회전 및 수평 반전과 같은 기하학적 변환은 이미지와 관련된 모든 어노테이션 사이의 대응 관계를 유지해야 한다. 변환 이후에도 경계 상자, 인스턴스 마스크, 시맨틱 마스크 및 객체 정체성이 서로 일관되어야 한다. 광도 증강(Photometric Augmentation)은 밝기, 대비 및 색상의 변화를 도입하여 서로 다른 영상 획득 조건에서 강건성을 향상시킬 수 있다.

인스턴스 분할 학습은 일반적으로 분류, 위치 추정 및 마스크 예측 손실을 결합한다. 분류 목적 함수는 올바른 객체 범주를 예측하도록 유도하고, 경계 상자 회귀 목적 함수는 위치 추정 성능을 향상시키며, 마스크 손실은 픽셀 수준의 객체 분리를 최적화한다. 파놉틱 분할은 여기에 배경 요소 범주를 위한 시맨틱 분할 목적 함수도 추가한다. 통합 학습 과정에서는 한 분기의 성능 향상이 다른 분기의 성능을 크게 저하시키지 않도록 여러 작업의 기여도를 적절하게 균형 조정해야 한다.

인스턴스 분할 평가는 일반적으로 마스크 평균 정밀도(Average Precision for Masks)를 사용하며, 이를 마스크 AP(Mask AP)라고 부른다. 이 지표는 여러 교집합 대비 합집합(Intersection over Union, IoU) 임계값에서 예측된 인스턴스 마스크를 평가하고 신뢰도 기반 순위를 고려한다. 객체 탐지 성능을 측정하기 위해 경계 상자 AP(Bounding Box AP)도 함께 보고할 수 있다. 두 지표를 함께 평가하면 오류가 객체 위치 추정, 범주 예측 또는 마스크 경계 추정 중 어느 부분에서 발생하는지 파악하는 데 도움이 된다.

파놉틱 분할은 파놉틱 품질(Panoptic Quality, PQ)이라는 전용 평가 지표를 도입한다. PQ는 인식 품질(Recognition Quality)과 분할 품질(Segmentation Quality)을 결합한다. 인식 품질은 모델이 객체 인스턴스를 얼마나 효과적으로 식별하고 정답과 일치시키는지를 측정하며, 분할 품질은 일치된 예측 영역과 정답 영역 사이의 공간적 중첩을 측정한다. 이 지표는 객체 인식과 픽셀 수준 분할 성능을 통합적으로 평가한다.

PQ의 인식 구성 요소는 정확하게 일치한 예측 세그먼트를 고려하고, 일치하지 않은 예측과 누락된 정답 영역에 불이익을 부여한다. 분할 구성 요소는 정확하게 일치한 세그먼트의 평균 IoU를 측정한다. 따라서 PQ는 올바른 의미 영역을 식별하는 능력과 해당 영역의 공간적 경계를 재현하는 능력을 모두 반영한다. 사물(Things)과 배경 요소(Stuff) 범주를 별도로 분석하면 모델의 강점과 약점에 대한 추가적인 정보를 얻을 수 있다.

인스턴스 분할은 산업 자동화(Industrial Automation)에서 중요한 응용 분야를 가진다. 제조 환경에서는 컨베이어를 따라 이동하는 개별 제품을 식별하거나, 서로 겹쳐 있는 부품을 분리하거나, 각 제품의 결함을 독립적으로 측정해야 할 수 있다. 시맨틱 분할은 일반적인 제품 범주를 식별할 수 있지만, 인스턴스 분할은 개별 제품을 구분하고 각각의 마스크를 생성한다. 이를 통해 객체 계수, 제품별 검사, 추적 및 불규칙한 표면 영역의 정밀한 측정이 가능해진다.

로봇 조작(Robotic Manipulation)에서 인스턴스 분할은 주변의 복잡한 환경으로부터 대상 객체를 분리하는 데 필요한 정보를 제공한다. 로봇은 동일한 범주에 속하는 여러 객체가 서로 가까이 배치되어 있거나 부분적으로 겹쳐 있는 상황에 직면할 수 있다. 개별 마스크를 사용하면 인식 시스템이 각 객체의 가시적인 경계를 추정하고 특정 조작 대상을 선택할 수 있다. 깊이 측정값과 기하학적 재구성(Geometric Reconstruction)을 결합하면 파지 지점 추정(Grasp Point Estimation)과 충돌을 고려한 조작 계획(Collision-aware Manipulation Planning)을 지원할 수 있다.

파놉틱 분할은 자율주행 차량과 이동 로봇에서 특히 유용하다. 이러한 시스템은 개별 객체와 연속적인 환경 영역을 모두 이해해야 하기 때문이다. 차량은 개별 보행자, 자동차 및 자전거를 구분하는 동시에 도로, 보도 및 식생도 식별해야 한다. 인스턴스 수준의 정보는 객체 추적과 충돌 회피를 지원하며, 배경 요소 수준의 시맨틱 정보는 주행 가능 영역 추정(Traversability Estimation)과 내비게이션을 지원한다. 파놉틱 분할은 이러한 상호 보완적인 표현을 하나의 통합된 장면 이해 프레임워크에서 제공한다.

피지컬 AI(Physical AI) 시스템에서 인스턴스 분할과 파놉틱 분할은 시각적 인식과 계획 및 행동을 연결하는 중간 표현(Intermediate Representation)으로 활용할 수 있다. 개별 객체 마스크는 조작, 객체 추적 및 상호작용 계획을 지원할 수 있다. 의미적 환경 영역은 내비게이션, 지형 해석 및 작업 경계 인식을 지원할 수 있다. 이러한 표현을 깊이 센싱(Depth Sensing), 위치 추정(Localization) 및 움직임 추정(Motion Estimation)과 통합하면 물리적 환경에 대한 더욱 완전한 이해를 제공할 수 있다.

실제 배포에서는 분할 품질, 추론 속도 및 계산 자원 요구사항 사이의 중요한 상충 관계를 고려해야 한다. Mask R-CNN은 정확한 인스턴스 마스크를 제공할 수 있지만 상당한 처리 시간과 메모리를 요구할 수 있다. YOLACT와 같은 실시간 아키텍처는 하드웨어 자원이 제한된 환경에서 더 높은 처리량을 제공할 수 있다. 파놉틱 시스템은 시맨틱 예측과 인스턴스 예측을 추가적으로 조정해야 하므로 후처리와 출력 통합의 복잡성이 증가한다.

엣지 배포(Edge Deployment)에서는 경량 백본, 입력 해상도 감소, 혼합 정밀도 추론(Mixed-precision Inference), 양자화(Quantization) 및 최적화된 런타임 엔진이 필요할 수 있다. NVIDIA TensorRT와 ONNX 기반 워크플로는 호환되는 하드웨어에서 효율적인 실행을 지원할 수 있다. 그러나 최적화 과정에서도 작은 객체의 인식, 경계 정확도 및 인스턴스 분리 성능을 보존해야 한다. 로보틱스와 산업 시스템에서는 분할 품질이 조금만 저하되어도 후속 측정, 파지 계획 또는 안전 관련 의사결정에 영향을 줄 수 있다.

시맨틱 분할, 인스턴스 분할 및 파놉틱 분할 중 어떤 방식을 선택할지는 응용 분야에서 필요한 정보에 따라 결정해야 한다. 시맨틱 분할은 환경 영역을 분류하는 것이 주요 목표인 경우 적합하다. 개별 객체를 구분하고 계수하거나 추적하거나 조작해야 하는 경우에는 인스턴스 분할이 더 적합하다. 개별 객체의 정체성과 주변 환경에 대한 완전한 의미적 표현을 모두 필요로 하는 시스템에는 파놉틱 분할이 적합하다.

인스턴스 분할과 파놉틱 분할은 CNN 기반 시각 인식의 발전 과정에서 중요한 진전을 나타낸다. 인스턴스 분할은 개별 객체의 정체성과 별도의 마스크를 도입하여 픽셀 수준 분류를 확장한다. 파놉틱 분할은 이러한 객체 수준 표현을 연속적인 환경 영역의 시맨틱 레이블링과 통합한다. 이 두 가지 접근 방식은 복잡한 시각 장면에 대한 더욱 포괄적인 이해를 제공하며, 고급 컴퓨터 비전, 산업 자동화, 로보틱스, 자율 시스템 및 피지컬 AI를 위한 중요한 기반을 형성한다.

## 11.05 Segmentation Losses [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Segmentation losses are essential components of CNN-based image segmentation because they define how a model measures the difference between predicted pixel-level regions and their corresponding ground truth annotations. Unlike image classification, where a model typically predicts one or several labels for an entire image, segmentation requires predictions for thousands or millions of individual pixels. Consequently, the loss function must evaluate both pixel-level classification accuracy and the spatial agreement between predicted and actual regions.

The primary objective of a segmentation loss function is to guide the network toward generating accurate semantic or instance masks. During training, the network produces a probability distribution for each pixel, while the ground truth mask provides the expected class assignment. The loss function compares these two representations and generates an optimization signal. Backpropagation then propagates this signal through the network to update its convolutional parameters and improve segmentation performance.

Segmentation loss functions must address several challenges that are less prominent in conventional image classification. These include severe class imbalance, irregular object boundaries, small foreground regions, overlapping structures, and differences in object size. For example, an industrial inspection image may contain a large background region and only a few pixels representing a surface defect. A model that predicts every pixel as background may achieve high pixel accuracy while completely failing to identify the defect. Therefore, selecting an appropriate loss function is critical.

Pixel-wise classification losses evaluate the predicted class probability independently at each pixel. Binary cross-entropy and categorical cross-entropy are among the most commonly used objectives. These losses are relatively straightforward to implement, provide stable gradients, and work effectively with many segmentation architectures. However, they do not directly measure the overall geometric overlap between predicted regions and ground truth masks. This limitation motivates the use of region-based losses and combined optimization objectives.

Binary Cross-Entropy (BCE) is widely used for binary image segmentation, where each pixel belongs to either the foreground or background category. The model generates a probability between zero and one for every pixel, representing the estimated likelihood of foreground membership. BCE compares this probability with the corresponding binary ground truth label. Incorrect predictions receive larger penalties, particularly when the model assigns high confidence to an incorrect class.

Mathematically, binary cross-entropy measures the negative logarithm of the predicted probability assigned to the correct binary label. When the ground truth indicates foreground, the loss penalizes low predicted foreground probabilities. When the ground truth indicates background, it penalizes high foreground probabilities. This formulation encourages the model to produce probabilities that are consistent with the annotated segmentation mask and provides a direct learning signal for every valid pixel.

BCE is generally combined with a sigmoid activation function, although modern implementations frequently use a numerically stable logits-based formulation. In this configuration, the network outputs raw logits rather than applying sigmoid explicitly before calculating the loss. The loss implementation internally performs the equivalent probability transformation using a stable mathematical operation. This approach reduces numerical instability and is generally preferred when implementing binary segmentation training pipelines.

For multiclass semantic segmentation, Categorical Cross-Entropy (CCE) is commonly used. Instead of predicting a single foreground probability, the network generates one score for each semantic category at every pixel. A softmax operation converts these scores into a probability distribution in which the probabilities across classes sum to one. The loss compares this distribution with the ground truth class assignment and penalizes incorrect predictions.

Categorical cross-entropy supports segmentation problems involving multiple semantic categories, such as roads, vehicles, pedestrians, buildings, and vegetation. For each valid pixel, the loss evaluates the probability assigned to its correct class. The network is encouraged to increase the probability of the target category while reducing the probabilities of competing categories. This process enables the model to learn discriminative pixel-level representations across different visual regions.

In practical implementations, multiclass segmentation may use either one-hot encoded target masks or integer class labels. One-hot encoding represents each pixel with a vector containing one active class position, while integer encoding stores only the corresponding class identifier. Both representations can support categorical cross-entropy, provided the selected loss implementation matches the target format. Integer labels are often more memory-efficient for high-resolution segmentation datasets.

Class imbalance is one of the most important problems in segmentation training. In many real-world images, background pixels occupy a much larger proportion of the image than foreground pixels. If all pixels contribute equally to the loss, the network may prioritize the dominant background category. As a result, small but operationally important regions may receive insufficient attention. This problem is particularly common in medical imaging, defect inspection, and remote sensing.

Weighted Cross-Entropy addresses class imbalance by assigning different importance values to different categories. Each pixel loss is multiplied by a class-specific weight determined by its ground truth category. Rare categories can receive larger weights, increasing their contribution to the total training objective. The weights may be calculated from class frequencies, inverse frequency distributions, or manually defined according to the operational importance of each category.

However, excessively large class weights can destabilize training and increase false-positive predictions. A rare class may receive such a strong optimization signal that the network begins incorrectly classifying background regions as foreground. Therefore, class weights should be selected carefully and evaluated using validation data. Effective weighting requires balancing the frequency of each category with the practical consequences of false-positive and false-negative predictions.

Dice Loss provides a region-based alternative to conventional pixel-wise classification losses. It is derived from the Dice coefficient, which measures the overlap between predicted and ground truth segmentation regions. Rather than evaluating every pixel independently, Dice-based optimization considers the relationship between the predicted foreground region and the actual foreground region. This characteristic makes it particularly useful when the target occupies a small proportion of the image.

The Dice coefficient is calculated using twice the overlap between predicted and ground truth regions divided by the sum of their individual sizes. A higher Dice coefficient indicates stronger agreement between the two masks. Dice Loss is commonly defined as one minus the Dice coefficient, allowing the model to minimize the loss while increasing spatial overlap. Small numerical smoothing terms are generally introduced to prevent division by zero when a target region is absent.

Dice Loss is especially effective in medical image segmentation, where organs, tumors, cells, and anatomical structures may occupy relatively small image regions. It is also useful in industrial defect segmentation, where scratches, cracks, and contamination may cover only a small portion of the inspected surface. Because the loss focuses on region overlap, it can provide a stronger learning signal for minority foreground regions than an unweighted pixel-wise objective.

A limitation of Dice Loss is that its optimization behavior depends on the spatial distribution of predicted probabilities across the entire region. It may produce less stable gradients during early training when predictions are very poor or when small target regions are present. Its behavior can also vary depending on whether the coefficient is calculated per image, per batch, or independently for each class. Therefore, the reduction strategy and aggregation method should be clearly defined.

Intersection over Union Loss, also known as IoU Loss or Jaccard Loss, is another region-based objective. IoU measures the intersection between predicted and ground truth regions divided by their union. A higher IoU indicates stronger spatial agreement, while a lower value indicates greater disagreement. IoU Loss is commonly defined as one minus the IoU value and directly encourages the model to improve the geometric overlap of segmentation regions.

Dice and IoU are mathematically related but produce different numerical behaviors. Both measure spatial overlap, although Dice generally gives a somewhat different weighting to the intersection relative to the combined region sizes. IoU is widely used in segmentation evaluation, while Dice is particularly common in medical imaging applications. The choice between them depends on the optimization objective, target distribution, and evaluation protocol used in the project.

Focal Loss was introduced to address the difficulty of learning from datasets containing large numbers of easy background examples and relatively few difficult foreground examples. It modifies cross-entropy by introducing a focusing factor that reduces the contribution of well-classified examples. Incorrectly classified or difficult examples receive relatively greater attention. This mechanism allows the network to concentrate its learning capacity on challenging pixels rather than repeatedly optimizing predictions that are already accurate.

The focusing parameter in Focal Loss controls how strongly easy examples are down-weighted. When the predicted probability of the correct class is already high, the loss contribution becomes smaller. When the prediction is incorrect or uncertain, the contribution remains relatively significant. An additional balancing parameter can adjust the relative importance of positive and negative classes. These properties make Focal Loss useful for highly imbalanced segmentation problems.

Tversky Loss extends the Dice-based formulation by introducing separate weighting parameters for false positives and false negatives. In some applications, these two error types have substantially different consequences. For example, failing to identify a dangerous medical lesion may be more serious than incorrectly marking a small surrounding region. Tversky Loss allows the optimization objective to reflect this difference by controlling the relative penalties associated with each error category.

The Tversky index measures overlap using the true positive region while explicitly incorporating false-positive and false-negative contributions. Its parameters determine how strongly each error type affects the final score. By adjusting these parameters, a segmentation model can be encouraged to prioritize sensitivity or precision according to application requirements. This flexibility is valuable in medical imaging, safety-related inspection, and industrial defect detection where missed regions and unnecessary alarms have different operational costs.

Focal Tversky Loss combines the Tversky formulation with a focusing mechanism similar to Focal Loss. It emphasizes difficult segmentation examples while retaining control over the relative importance of false positives and false negatives. This combination can be useful when the target class is extremely small and the cost of missing foreground regions is high. However, its additional parameters require careful tuning to avoid unstable optimization or excessive sensitivity to noisy annotations.

Boundary Loss focuses on the geometric accuracy of predicted object boundaries rather than relying exclusively on region overlap. Conventional pixel-wise losses may produce reasonable region predictions while still generating inaccurate contours. Boundary Loss introduces distance information derived from ground truth boundaries, encouraging predicted segmentation regions to align more closely with the actual object boundaries. This approach is particularly useful when precise geometric delineation is essential.

In industrial inspection, boundary accuracy may directly influence measurements such as crack width, scratch length, damaged surface area, or coating thickness variation. A segmentation mask that identifies the general defect region but produces inaccurate boundaries may lead to incorrect measurements. Boundary-aware objectives can therefore complement region-based losses when the final application depends on geometric precision rather than only detecting the presence of a defect.

Lovasz-Softmax Loss is another important objective designed to optimize a surrogate of the Intersection over Union metric. Since the discrete IoU metric is not directly differentiable in its ordinary form, Lovasz-Softmax provides a differentiable approximation suitable for gradient-based optimization. It is particularly relevant when mean IoU is the primary evaluation metric. By connecting training objectives more closely with evaluation criteria, it can improve alignment between model optimization and reported segmentation performance.

Different segmentation losses can be combined to exploit their complementary properties. A common strategy is to combine cross-entropy with Dice Loss. Cross-entropy provides stable pixel-level classification gradients, while Dice Loss encourages stronger region overlap. The combined objective allows the model to learn both accurate individual pixel classifications and coherent spatial regions. This approach is widely used in medical image segmentation and can also be effective in industrial visual inspection.

A combined loss function is generally expressed as a weighted sum of its individual components. The weights determine the relative contribution of pixel-wise classification, region overlap, boundary accuracy, or other objectives. For example, a model may use a combination of BCE and Dice Loss for binary segmentation, or categorical cross-entropy and multiclass Dice Loss for semantic segmentation. The optimal weighting depends on dataset characteristics and the practical requirements of the target application.

The reduction strategy used in loss calculation is also important. Loss values may be averaged across all valid pixels, calculated independently for each image, or aggregated across a complete batch. These approaches can produce different optimization behavior, especially when images contain substantially different foreground proportions. Per-image aggregation gives each image a more independent contribution, whereas global aggregation allows images with more valid pixels to contribute more strongly.

Ignore regions and unlabeled pixels must be handled carefully during segmentation training. Some datasets contain areas where reliable annotations are unavailable or where the class is intentionally excluded from evaluation. These pixels should not contribute to the loss calculation. Many segmentation frameworks provide an ignore index or validity mask that excludes such locations from optimization. Proper handling prevents uncertain annotations from introducing misleading gradients.

Another important consideration is the treatment of empty target regions. Some training images may not contain any foreground object or defect. In such cases, region-based losses require careful numerical handling because the intersection and union calculations may involve zero values. Smoothing constants, valid-class masking, and explicit empty-region policies can prevent undefined calculations and ensure that background-only images contribute appropriately to training.

The selection of a segmentation loss should also consider the architecture and prediction format. Binary segmentation models commonly use sigmoid-based outputs with BCE or BCE-based combinations. Multiclass semantic segmentation generally uses softmax outputs with categorical cross-entropy or multiclass region-based losses. Instance segmentation requires additional consideration because each object has an independent mask and may involve separate classification and localization objectives. Panoptic segmentation combines semantic and instance-level learning requirements.

In practical training workflows, loss values should be monitored together with independent validation metrics. A decreasing training loss does not necessarily indicate that the segmentation boundaries are improving or that the model generalizes to unseen images. Validation IoU, Dice coefficient, pixel accuracy, precision, recall, and boundary measurements can reveal different types of errors. Visual inspection of predicted masks is also important because numerical metrics may not fully represent operational quality.

For industrial defect segmentation, the choice of loss function should reflect the physical characteristics and inspection priorities of the target defects. Thin cracks may require greater emphasis on boundary accuracy and sensitivity, while large damaged regions may benefit from region-overlap objectives. When missing a defect is more costly than generating an unnecessary alarm, false-negative penalties may be increased. Conversely, when false-positive regions create expensive downstream inspection or rejection operations, precision should receive greater attention.

In robotics and Physical AI applications, segmentation losses influence the reliability of spatial representations used by downstream systems. An inaccurate object boundary may affect grasp point estimation, object measurement, collision avoidance, or navigation decisions. Therefore, optimizing only average pixel accuracy may be insufficient. The loss design should reflect the geometric and semantic information required by the robot, including small obstacles, thin structures, object separation, and critical environmental boundaries.

The computational behavior of loss functions also matters when training large segmentation models. Some region-based and boundary-aware objectives require additional tensor operations, class-wise aggregation, or distance map calculations. These operations may increase training memory consumption and computation time. Efficient implementation, numerical stability, and compatibility with automatic differentiation are important considerations when designing large-scale training pipelines.

Segmentation loss functions ultimately determine how a CNN learns to transform visual input into accurate spatial representations. Binary and categorical cross-entropy provide fundamental pixel-level classification objectives, while Dice, IoU, Focal, Tversky, Boundary, and Lovasz-based losses address specific challenges involving overlap, class imbalance, difficult pixels, and geometric precision. Combining these objectives allows segmentation models to balance classification accuracy with spatial consistency.

Understanding segmentation losses is essential for developing reliable models for medical imaging, industrial inspection, autonomous systems, robotics, and Physical AI. No single loss function is optimal for every segmentation problem. The appropriate objective must be selected according to class distribution, target geometry, annotation quality, evaluation metrics, and the consequences of different prediction errors. A carefully designed loss function provides the optimization foundation for producing segmentation results that are not only numerically accurate but also meaningful for real-world perception and decision-making.

분할 손실 함수(Segmentation Loss)는 CNN 기반 이미지 분할(Image Segmentation)에서 핵심적인 구성 요소로, 모델이 예측한 픽셀 수준의 영역과 이에 대응하는 정답 어노테이션(Ground Truth Annotation) 사이의 차이를 측정하는 기준을 정의한다. 이미지 분류(Image Classification)는 일반적으로 이미지 전체에 대해 하나 또는 여러 개의 레이블을 예측하지만, 이미지 분할은 수천 또는 수백만 개의 개별 픽셀에 대한 예측을 요구한다. 따라서 손실 함수는 픽셀 수준의 분류 정확도와 예측 영역 및 실제 영역 사이의 공간적 일치도를 모두 평가해야 한다.

분할 손실 함수의 주요 목적은 네트워크가 정확한 시맨틱 마스크(Semantic Mask) 또는 인스턴스 마스크(Instance Mask)를 생성하도록 유도하는 것이다. 학습 과정에서 네트워크는 각 픽셀에 대한 확률 분포를 생성하고, 정답 마스크는 기대되는 클래스 할당 정보를 제공한다. 손실 함수는 이 두 표현을 비교하여 최적화 신호를 생성한다. 이후 역전파(Backpropagation)는 이 신호를 네트워크 전체에 전달하여 합성곱 파라미터(Convolutional Parameter)를 갱신하고 분할 성능을 향상시킨다.

분할 손실 함수는 기존 이미지 분류에서는 상대적으로 두드러지지 않는 여러 문제를 해결해야 한다. 여기에는 심각한 클래스 불균형(Class Imbalance), 불규칙한 객체 경계, 작은 전경 영역, 중첩된 구조 및 객체 크기의 차이가 포함된다. 예를 들어 산업 검사 이미지에는 넓은 배경 영역과 표면 결함을 나타내는 소수의 픽셀만 포함될 수 있다. 모든 픽셀을 배경으로 예측하는 모델은 높은 픽셀 정확도를 달성하면서도 결함 식별에는 완전히 실패할 수 있다. 따라서 적절한 손실 함수를 선택하는 것은 매우 중요하다.

픽셀 단위 분류 손실(Pixel-wise Classification Loss)은 각 픽셀에서 예측된 클래스 확률을 독립적으로 평가한다. 이진 교차 엔트로피(Binary Cross-Entropy)와 범주형 교차 엔트로피(Categorical Cross-Entropy)는 가장 일반적으로 사용되는 목적 함수(Objective Function)에 속한다. 이러한 손실은 구현이 비교적 간단하고 안정적인 그래디언트(Gradient)를 제공하며 다양한 분할 아키텍처에서 효과적으로 작동한다. 그러나 예측 영역과 정답 마스크 사이의 전체적인 기하학적 중첩을 직접 측정하지는 않는다. 이러한 한계 때문에 영역 기반 손실(Region-based Loss)과 복합 최적화 목적(Combined Optimization Objective)이 활용된다.

이진 교차 엔트로피(Binary Cross-Entropy, BCE)는 각 픽셀이 전경(Foreground) 또는 배경(Background)에 속하는 이진 이미지 분할(Binary Image Segmentation)에 널리 사용된다. 모델은 모든 픽셀에 대해 0과 1 사이의 확률을 생성하며, 이는 해당 픽셀이 전경에 속할 가능성을 나타낸다. BCE는 이 확률을 이에 대응하는 이진 정답 레이블과 비교한다. 잘못된 예측에는 더 큰 페널티가 부여되며, 특히 모델이 잘못된 클래스에 높은 확신을 부여하는 경우 손실이 커진다.

수학적으로 이진 교차 엔트로피는 올바른 이진 레이블에 할당된 예측 확률의 음의 로그값을 측정한다. 정답이 전경을 나타내면 낮은 전경 예측 확률에 페널티를 부여한다. 반대로 정답이 배경을 나타내면 높은 전경 예측 확률에 페널티를 부여한다. 이러한 구조는 모델이 어노테이션된 분할 마스크와 일치하는 확률을 생성하도록 유도하며, 모든 유효한 픽셀에 직접적인 학습 신호를 제공한다.

BCE는 일반적으로 시그모이드 활성화 함수(Sigmoid Activation Function)와 함께 사용되지만, 현대적인 구현에서는 수치적으로 안정적인 로짓 기반 방식(Logits-based Formulation)을 자주 사용한다. 이 구성에서는 네트워크가 시그모이드를 명시적으로 적용하기 전의 원시 로짓(Raw Logits)을 출력한다. 손실 함수 내부에서 안정적인 수학적 연산을 통해 이에 상응하는 확률 변환을 수행한다. 이러한 접근 방식은 수치적 불안정성을 줄이며 이진 분할 학습 파이프라인을 구현할 때 일반적으로 권장된다.

다중 클래스 시맨틱 분할(Multiclass Semantic Segmentation)에서는 범주형 교차 엔트로피(Categorical Cross-Entropy, CCE)가 일반적으로 사용된다. 단일 전경 확률을 예측하는 대신 네트워크는 각 픽셀에 대해 모든 의미 범주에 해당하는 점수를 생성한다. 소프트맥스 연산(Softmax Operation)은 이러한 점수를 확률 분포로 변환하며, 각 클래스의 확률 합은 1이 된다. 손실 함수는 이 분포를 정답 클래스 할당과 비교하여 잘못된 예측에 페널티를 부여한다.

범주형 교차 엔트로피는 도로, 차량, 보행자, 건물 및 식생과 같이 여러 의미 범주가 포함된 분할 문제를 지원한다. 각 유효 픽셀에 대해 손실 함수는 해당 픽셀의 올바른 클래스에 할당된 확률을 평가한다. 네트워크는 정답 범주의 확률을 높이고 경쟁하는 다른 범주의 확률을 낮추도록 학습된다. 이러한 과정을 통해 서로 다른 시각적 영역을 구별하는 픽셀 수준의 판별 표현(Discriminative Representation)을 학습할 수 있다.

실제 구현에서 다중 클래스 분할은 원-핫 인코딩(One-hot Encoding)된 정답 마스크 또는 정수형 클래스 레이블(Integer Class Label)을 사용할 수 있다. 원-핫 인코딩은 각 픽셀을 하나의 활성 클래스 위치를 가진 벡터로 표현하며, 정수형 인코딩은 해당 클래스 식별자만 저장한다. 두 방식 모두 정답 형식과 선택한 손실 함수 구현이 일치한다면 범주형 교차 엔트로피를 사용할 수 있다. 정수형 레이블은 고해상도 분할 데이터셋에서 메모리 효율성이 더 높은 경우가 많다.

클래스 불균형(Class Imbalance)은 분할 학습에서 가장 중요한 문제 중 하나이다. 실제 이미지에서는 배경 픽셀이 전경 픽셀보다 훨씬 큰 비율을 차지하는 경우가 많다. 모든 픽셀이 손실에 동일하게 기여하면 네트워크는 지배적인 배경 범주를 우선적으로 학습할 수 있다. 그 결과 작지만 운영상 중요한 영역은 충분한 관심을 받지 못할 수 있다. 이러한 문제는 의료 영상, 결함 검사 및 원격 탐사 분야에서 특히 자주 발생한다.

가중 교차 엔트로피(Weighted Cross-Entropy)는 클래스 불균형을 해결하기 위해 범주별로 서로 다른 중요도를 할당한다. 각 픽셀의 손실에 해당 픽셀의 정답 범주에 따라 결정되는 클래스별 가중치를 곱한다. 빈도가 낮은 범주에는 더 높은 가중치를 부여하여 전체 학습 목적에서 해당 범주의 기여도를 증가시킬 수 있다. 가중치는 클래스 빈도, 역빈도 분포 또는 각 범주의 운영상 중요도에 따라 수동으로 설정할 수 있다.

그러나 지나치게 큰 클래스 가중치는 학습을 불안정하게 만들고 거짓 양성(False Positive) 예측을 증가시킬 수 있다. 희소 클래스에 지나치게 강한 최적화 신호가 부여되면 네트워크가 배경 영역을 전경으로 잘못 분류하기 시작할 수 있다. 따라서 클래스 가중치는 신중하게 선택하고 검증 데이터(Validation Data)를 통해 평가해야 한다. 효과적인 가중치 설정을 위해서는 각 범주의 빈도와 거짓 양성 및 거짓 음성(False Negative)이 초래하는 실제 결과 사이의 균형을 고려해야 한다.

Dice 손실(Dice Loss)은 기존 픽셀 단위 분류 손실에 대한 영역 기반 대안이다. 이는 예측된 분할 영역과 정답 분할 영역 사이의 중첩을 측정하는 Dice 계수(Dice Coefficient)에서 유도된다. 모든 픽셀을 독립적으로 평가하는 대신 예측된 전경 영역과 실제 전경 영역 사이의 관계를 고려한다. 이러한 특성 때문에 대상이 이미지에서 차지하는 비율이 작은 경우 특히 유용하다.

Dice 계수는 예측 영역과 정답 영역 사이의 중첩에 2를 곱한 값을 각 영역의 크기 합으로 나누어 계산한다. Dice 계수가 높을수록 두 마스크 사이의 일치도가 높다는 것을 의미한다. Dice 손실은 일반적으로 1에서 Dice 계수를 뺀 값으로 정의되며, 이를 통해 모델이 손실을 최소화하면서 공간적 중첩을 증가시키도록 유도한다. 정답 영역이 존재하지 않아 나눗셈 문제가 발생하는 상황을 방지하기 위해 일반적으로 작은 수치적 스무딩 값(Smoothing Term)을 추가한다.

Dice 손실은 장기, 종양, 세포 및 해부학적 구조가 이미지에서 상대적으로 작은 영역을 차지할 수 있는 의료 영상 분할(Medical Image Segmentation)에서 특히 효과적이다. 또한 스크래치, 균열 및 오염이 검사 표면의 작은 부분만 차지하는 산업 결함 분할(Industrial Defect Segmentation)에도 유용하다. 이 손실은 영역 중첩에 집중하기 때문에 가중치가 없는 픽셀 단위 목적 함수보다 소수의 전경 영역에 더 강한 학습 신호를 제공할 수 있다.

Dice 손실의 한계는 최적화 과정이 전체 영역에 걸쳐 예측 확률이 공간적으로 분포하는 방식에 영향을 받는다는 점이다. 예측이 매우 부정확하거나 작은 대상 영역이 존재하는 초기 학습 단계에서는 그래디언트가 상대적으로 불안정해질 수 있다. 또한 계수를 이미지별, 배치별 또는 클래스별로 독립적으로 계산하는지에 따라 동작이 달라질 수 있다. 따라서 손실 감소 방식(Reduction Strategy)과 집계 방법(Aggregation Method)을 명확하게 정의해야 한다.

교집합 대비 합집합 손실(Intersection over Union Loss)은 IoU 손실 또는 자카드 손실(Jaccard Loss)이라고도 하며, 또 다른 영역 기반 목적 함수이다. IoU는 예측 영역과 정답 영역의 교집합을 합집합으로 나누어 측정한다. IoU가 높을수록 두 영역의 공간적 일치도가 높으며, 낮을수록 불일치가 크다는 것을 의미한다. IoU 손실은 일반적으로 1에서 IoU 값을 뺀 값으로 정의되며, 분할 영역의 기하학적 중첩을 개선하도록 모델을 직접 유도한다.

Dice와 IoU는 수학적으로 서로 관련되어 있지만 수치적 동작에는 차이가 있다. 두 지표 모두 공간적 중첩을 측정하지만, Dice는 교집합을 전체 영역 크기와 비교하는 방식에서 IoU와 다른 가중 특성을 가진다. IoU는 분할 평가에서 널리 사용되며, Dice는 의료 영상 분야에서 특히 자주 사용된다. 두 손실 중 어느 것을 선택할지는 최적화 목적, 대상 데이터의 분포 및 프로젝트에서 사용하는 평가 프로토콜에 따라 달라진다.

포컬 손실(Focal Loss)은 학습이 쉬운 배경 사례가 매우 많고 어려운 전경 사례가 상대적으로 적은 데이터셋에서 학습 문제를 해결하기 위해 도입되었다. 교차 엔트로피에 집중 계수(Focusing Factor)를 추가하여 이미 정확하게 분류된 사례의 기여도를 줄인다. 잘못 분류되었거나 어려운 사례에는 상대적으로 더 많은 관심을 부여한다. 이러한 메커니즘은 이미 정확한 예측을 반복적으로 최적화하는 대신 어려운 픽셀에 학습 능력을 집중하도록 한다.

포컬 손실의 집중 파라미터(Focusing Parameter)는 학습이 쉬운 사례의 가중치를 얼마나 강하게 낮출지 제어한다. 정답 클래스에 대한 예측 확률이 이미 높으면 손실 기여도가 작아진다. 반대로 예측이 잘못되었거나 불확실하면 손실 기여도가 상대적으로 크게 유지된다. 추가적인 균형 파라미터(Balancing Parameter)를 사용하면 양성 클래스와 음성 클래스의 상대적인 중요도를 조정할 수 있다. 이러한 특성은 클래스 불균형이 심한 분할 문제에서 포컬 손실을 유용하게 만든다.

Tversky 손실(Tversky Loss)은 거짓 양성과 거짓 음성에 서로 다른 가중치를 도입하여 Dice 기반 공식을 확장한 것이다. 일부 응용 분야에서는 이 두 오류 유형이 초래하는 결과가 크게 다르다. 예를 들어 위험한 의료 병변을 식별하지 못하는 것은 주변의 작은 영역을 잘못 표시하는 것보다 더 심각할 수 있다. Tversky 손실은 각 오류 유형에 부여되는 상대적인 페널티를 제어함으로써 이러한 차이를 최적화 목적에 반영할 수 있도록 한다.

Tversky 지수(Tversky Index)는 참 양성(True Positive) 영역을 기준으로 중첩을 측정하면서 거짓 양성과 거짓 음성의 기여도를 명시적으로 반영한다. 각 파라미터는 최종 점수에 두 오류 유형이 얼마나 강하게 영향을 미치는지 결정한다. 이러한 파라미터를 조정하면 응용 분야의 요구사항에 따라 분할 모델이 재현율(Recall) 또는 정밀도(Precision)를 우선하도록 유도할 수 있다. 이러한 유연성은 누락된 영역과 불필요한 경보가 서로 다른 운영 비용을 발생시키는 의료 영상, 안전 관련 검사 및 산업 결함 탐지에서 유용하다.

포컬 Tversky 손실(Focal Tversky Loss)은 Tversky 공식을 포컬 손실과 유사한 집중 메커니즘과 결합한 것이다. 거짓 양성과 거짓 음성의 상대적인 중요도를 제어하면서 어려운 분할 사례를 강조한다. 대상 클래스가 극도로 작고 전경 영역을 놓치는 비용이 큰 경우 유용할 수 있다. 그러나 추가적인 파라미터를 신중하게 조정하지 않으면 최적화가 불안정해지거나 노이즈가 있는 어노테이션에 지나치게 민감해질 수 있다.

경계 손실(Boundary Loss)은 영역 중첩에만 의존하는 대신 예측된 객체 경계의 기하학적 정확도에 집중한다. 기존 픽셀 단위 손실은 영역 예측이 합리적이더라도 부정확한 윤곽을 생성할 수 있다. 경계 손실은 정답 경계에서 계산한 거리 정보를 도입하여 예측된 분할 영역이 실제 객체 경계에 더욱 가깝게 정렬되도록 유도한다. 이러한 접근 방식은 정밀한 기하학적 경계 추출이 중요한 경우 특히 유용하다.

산업 검사에서 경계 정확도는 균열 폭, 스크래치 길이, 손상된 표면적 또는 코팅 두께 변화와 같은 측정값에 직접적인 영향을 줄 수 있다. 결함의 일반적인 영역을 식별하더라도 경계가 부정확한 분할 마스크는 잘못된 측정 결과를 초래할 수 있다. 따라서 최종 응용 분야가 결함의 존재 여부뿐만 아니라 기하학적 정밀도에 의존한다면 경계 인식 손실(Boundary-aware Loss)은 영역 기반 손실을 보완할 수 있다.

Lovasz-Softmax 손실(Lovasz-Softmax Loss)은 교집합 대비 합집합(IoU) 지표의 대리 목적 함수(Surrogate Objective)를 최적화하도록 설계된 또 다른 중요한 손실 함수이다. 일반적인 이산형 IoU 지표는 직접적으로 미분할 수 없기 때문에 Lovasz-Softmax는 그래디언트 기반 최적화에 적합한 미분 가능한 근사값을 제공한다. 평균 IoU(mIoU)가 주요 평가 지표인 경우 특히 관련성이 높다. 학습 목적 함수를 평가 기준에 더욱 가깝게 연결함으로써 모델 최적화와 실제 분할 평가 결과 사이의 일치도를 향상시킬 수 있다.

서로 다른 분할 손실을 결합하면 각 손실이 가진 상호 보완적인 특성을 활용할 수 있다. 일반적인 전략은 교차 엔트로피와 Dice 손실을 결합하는 것이다. 교차 엔트로피는 안정적인 픽셀 수준의 분류 그래디언트를 제공하고, Dice 손실은 더욱 강한 영역 중첩을 유도한다. 이러한 복합 목적 함수를 사용하면 모델은 개별 픽셀을 정확하게 분류하는 동시에 공간적으로 일관된 영역을 학습할 수 있다. 이 접근 방식은 의료 영상 분할에서 널리 사용되며 산업용 시각 검사에서도 효과적일 수 있다.

복합 손실 함수(Combined Loss Function)는 일반적으로 개별 손실 구성 요소의 가중합(Weighted Sum)으로 표현된다. 각 가중치는 픽셀 단위 분류, 영역 중첩, 경계 정확도 또는 기타 목적 함수의 상대적인 기여도를 결정한다. 예를 들어 이진 분할 모델은 BCE와 Dice 손실을 결합할 수 있으며, 시맨틱 분할 모델은 범주형 교차 엔트로피와 다중 클래스 Dice 손실을 함께 사용할 수 있다. 최적의 가중치 조합은 데이터셋의 특성과 대상 응용 분야의 실제 요구사항에 따라 달라진다.

손실 계산에 사용되는 감소 방식(Reduction Strategy)도 중요하다. 손실값은 모든 유효 픽셀에 대해 평균을 계산하거나, 이미지별로 독립적으로 계산하거나, 전체 배치(Batch)에 걸쳐 집계할 수 있다. 특히 이미지마다 전경 비율이 크게 다른 경우 이러한 접근 방식은 서로 다른 최적화 동작을 유발할 수 있다. 이미지별 집계는 각 이미지가 상대적으로 독립적인 기여도를 갖도록 하며, 전역 집계(Global Aggregation)는 유효 픽셀이 많은 이미지가 전체 손실에 더 크게 기여하도록 한다.

무시 영역(Ignore Region)과 레이블이 지정되지 않은 픽셀은 분할 학습에서 신중하게 처리해야 한다. 일부 데이터셋에는 신뢰할 수 있는 어노테이션이 없거나 평가 대상에서 의도적으로 제외된 영역이 포함될 수 있다. 이러한 픽셀은 손실 계산에 포함되지 않아야 한다. 많은 분할 프레임워크는 최적화 과정에서 특정 위치를 제외하는 무시 인덱스(Ignore Index) 또는 유효성 마스크(Validity Mask)를 제공한다. 이를 적절하게 처리하면 불확실한 어노테이션이 잘못된 그래디언트를 생성하는 것을 방지할 수 있다.

또 다른 중요한 고려사항은 빈 정답 영역(Empty Target Region)의 처리 방식이다. 일부 학습 이미지에는 전경 객체나 결함이 전혀 포함되지 않을 수 있다. 이러한 경우 영역 기반 손실은 교집합과 합집합 계산에 0이 포함될 수 있으므로 신중한 수치 처리가 필요하다. 스무딩 상수(Smoothing Constant), 유효 클래스 마스킹(Valid-class Masking) 및 명시적인 빈 영역 처리 정책을 사용하면 정의되지 않은 계산을 방지하고 배경만 포함된 이미지가 학습에 적절하게 기여하도록 할 수 있다.

분할 손실의 선택은 아키텍처와 예측 형식도 고려해야 한다. 이진 분할 모델은 일반적으로 시그모이드 기반 출력과 BCE 또는 BCE 기반 복합 손실을 사용한다. 다중 클래스 시맨틱 분할은 일반적으로 소프트맥스 출력과 범주형 교차 엔트로피 또는 다중 클래스 영역 기반 손실을 사용한다. 인스턴스 분할은 각 객체가 독립적인 마스크를 가지며 별도의 분류 및 위치 추정 목적 함수를 포함할 수 있으므로 추가적인 고려가 필요하다. 파놉틱 분할은 시맨틱 수준과 인스턴스 수준의 학습 요구사항을 함께 처리한다.

실제 학습 워크플로에서는 손실값을 독립적인 검증 지표와 함께 모니터링해야 한다. 학습 손실(Training Loss)이 감소한다고 해서 반드시 분할 경계가 개선되거나 모델이 보지 못한 이미지에 대해 일반화 성능을 확보했다는 의미는 아니다. 검증 IoU, Dice 계수, 픽셀 정확도, 정밀도, 재현율 및 경계 측정값은 서로 다른 유형의 오류를 보여줄 수 있다. 예측 마스크를 시각적으로 검사하는 것도 중요하다. 수치 지표만으로는 실제 운영 품질을 완전히 나타내지 못할 수 있기 때문이다.

산업 결함 분할(Industrial Defect Segmentation)에서는 손실 함수의 선택이 대상 결함의 물리적 특성과 검사 우선순위를 반영해야 한다. 가느다란 균열은 경계 정확도와 민감도(Sensitivity)를 더 강조해야 할 수 있으며, 넓은 손상 영역은 영역 중첩 목적 함수의 이점을 얻을 수 있다. 결함을 놓치는 비용이 불필요한 경보를 발생시키는 비용보다 크다면 거짓 음성에 대한 페널티를 높일 수 있다. 반대로 거짓 양성 영역이 후속 검사나 제품 폐기 과정에서 높은 비용을 발생시킨다면 정밀도를 더욱 중요하게 고려해야 한다.

로보틱스와 피지컬 AI(Physical AI) 응용 분야에서 분할 손실은 후속 시스템이 사용하는 공간 표현의 신뢰성에 영향을 미친다. 부정확한 객체 경계는 파지 지점 추정, 객체 측정, 충돌 회피 또는 내비게이션 의사결정에 영향을 줄 수 있다. 따라서 평균 픽셀 정확도만을 최적화하는 것으로는 충분하지 않을 수 있다. 손실 설계는 작은 장애물, 가느다란 구조, 객체 분리 및 중요한 환경 경계를 포함하여 로봇에 필요한 기하학적·의미적 정보를 반영해야 한다.

대규모 분할 모델을 학습할 때는 손실 함수의 계산 특성도 중요하다. 일부 영역 기반 및 경계 인식 손실은 추가적인 텐서 연산, 클래스별 집계 또는 거리 맵(Distance Map) 계산을 요구한다. 이러한 연산은 학습 메모리 사용량과 계산 시간을 증가시킬 수 있다. 대규모 학습 파이프라인을 설계할 때는 효율적인 구현, 수치적 안정성 및 자동 미분(Automatic Differentiation)과의 호환성을 고려해야 한다.

분할 손실 함수는 궁극적으로 CNN이 시각적 입력을 정확한 공간 표현으로 변환하는 방법을 결정한다. 이진 및 범주형 교차 엔트로피는 기본적인 픽셀 수준 분류 목적을 제공하며, Dice, IoU, Focal, Tversky, Boundary 및 Lovasz 기반 손실은 중첩, 클래스 불균형, 어려운 픽셀 및 기하학적 정밀도와 관련된 특정 문제를 해결한다. 이러한 목적 함수를 결합하면 분할 모델이 분류 정확도와 공간적 일관성 사이에서 균형을 유지하도록 할 수 있다.

분할 손실 함수를 이해하는 것은 의료 영상, 산업 검사, 자율 시스템, 로보틱스 및 피지컬 AI를 위한 신뢰성 있는 모델을 개발하는 데 필수적이다. 모든 분할 문제에 최적인 단일 손실 함수는 존재하지 않는다. 적절한 목적 함수는 클래스 분포, 대상의 기하학적 특성, 어노테이션 품질, 평가 지표 및 서로 다른 예측 오류가 초래하는 결과를 고려하여 선택해야 한다. 신중하게 설계된 손실 함수는 수치적으로 정확할 뿐만 아니라 실제 환경의 인식과 의사결정에도 의미 있게 활용할 수 있는 분할 결과를 생성하는 최적화 기반을 제공한다.

## 11.06 mIoU Dice and Pixel Accuracy [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Pixel Accuracy, mean Intersection over Union (mIoU), and the Dice coefficient are three fundamental evaluation metrics used to measure the performance of image segmentation models. They quantify different aspects of prediction quality, including the proportion of correctly classified pixels, the spatial overlap between predicted and ground truth regions, and the agreement between segmented objects. Understanding their mathematical definitions and practical characteristics is essential for evaluating CNN-based segmentation architectures such as U-Net, SegNet, DeepLab, and modern instance segmentation networks.

Image segmentation differs from conventional image classification because the model must assign a category to every valid pixel. Consequently, evaluation must consider not only whether the predicted categories are correct but also whether the predicted spatial regions correspond accurately to the actual objects. A model may classify most pixels correctly while failing to identify small but important foreground regions. Therefore, multiple complementary evaluation metrics are necessary to obtain a reliable understanding of segmentation performance.

Pixel Accuracy measures the proportion of correctly classified pixels among all valid pixels in an image or dataset. It is calculated by dividing the number of correctly predicted pixels by the total number of evaluated pixels. In multiclass segmentation, a pixel is considered correct when its predicted class matches its ground truth class. This metric provides an intuitive measurement of overall pixel-level classification performance and is straightforward to calculate.

For a segmentation model with a large number of correctly classified background pixels, Pixel Accuracy can become misleading. Consider an industrial inspection image in which the background occupies 98 percent of the image and defects occupy only 2 percent. A model that classifies every pixel as background achieves 98 percent Pixel Accuracy despite failing to detect any defects. This example demonstrates why Pixel Accuracy alone is insufficient for evaluating datasets with significant foreground-background imbalance.

Pixel Accuracy is particularly useful when the distribution of semantic categories is relatively balanced and the overall correctness of pixel classification is important. It can also serve as a basic diagnostic metric during model development. However, it should generally be reported alongside region-based metrics such as IoU and Dice. In applications involving rare defects, small objects, or safety-critical regions, Pixel Accuracy should not be interpreted as the primary indicator of segmentation quality.

Mean Pixel Accuracy is a related metric that calculates accuracy separately for each semantic class and then averages the resulting values. Unlike global Pixel Accuracy, it prevents dominant classes from completely determining the final score. For example, the accuracy of the road, vehicle, pedestrian, and building categories can be calculated independently before computing their arithmetic mean. This provides a more balanced view of class-level prediction performance.

Intersection over Union (IoU), also known as the Jaccard Index, measures the overlap between a predicted segmentation region and its corresponding ground truth region. It is calculated by dividing the intersection of the two regions by their union. The intersection represents pixels correctly assigned to the target region, while the union includes all pixels belonging to either the predicted region or the ground truth region. IoU therefore directly evaluates spatial agreement.

The IoU value ranges from zero to one, where zero indicates no overlap and one indicates perfect agreement. A higher IoU indicates that the predicted segmentation region more closely matches the actual target region. Unlike Pixel Accuracy, IoU explicitly considers both correctly predicted foreground pixels and errors caused by incorrectly included or omitted regions. This makes it particularly useful when evaluating object boundaries and foreground segmentation quality.

IoU can be understood through the confusion matrix components of True Positive, False Positive, and False Negative. True Positive represents pixels correctly identified as belonging to the target class. False Positive represents background pixels incorrectly classified as target pixels. False Negative represents target pixels that the model fails to identify. True Negative is not included directly in the standard IoU formula, which reduces the influence of large background regions.

For binary segmentation, IoU is calculated independently for the foreground class by dividing True Positive by the sum of True Positive, False Positive, and False Negative. This formulation makes IoU sensitive to both over-segmentation and under-segmentation. If the predicted region is larger than the actual object, False Positive pixels increase. If the predicted region is smaller, False Negative pixels increase. Both conditions reduce the resulting IoU score.

In multiclass semantic segmentation, IoU is generally calculated independently for every class. Each class is treated as the target category, while all other categories are treated as non-target categories. The resulting class-specific IoU values provide information about how accurately the model identifies each semantic region. This is particularly important when a segmentation system must distinguish several object categories with different visual characteristics and spatial distributions.

Mean Intersection over Union (mIoU) is calculated by taking the arithmetic mean of the IoU values across all evaluated classes. Each class generally receives equal importance in this averaging process, regardless of the number of pixels it occupies. This characteristic makes mIoU more informative than global Pixel Accuracy when the dataset contains substantial class imbalance. A small but important category can influence the final score even when it represents only a small portion of the image.

The calculation of mIoU requires a clear definition of which classes are included in the evaluation. Some datasets contain background categories, ignored regions, or classes that do not appear in every evaluation sample. If a class has no ground truth pixels and no predicted pixels, its IoU may involve an undefined denominator. Evaluation implementations must define how such cases are handled, commonly by excluding invalid classes from the average or applying an explicitly documented convention.

There are different ways to aggregate IoU across images and datasets. One approach calculates a confusion matrix over the entire evaluation dataset and then computes IoU for each class from the accumulated counts. This method is commonly referred to as dataset-level or global aggregation. Another approach calculates IoU independently for each image and averages the resulting values. These approaches may produce different results because they assign different effective weights to images with different pixel distributions.

Dataset-level mIoU is widely used in semantic segmentation benchmarks because it provides a consistent class-level evaluation across the entire dataset. It prevents images containing very few pixels from contributing the same overall weight as images containing large numbers of pixels. Image-level averaging can nevertheless be useful when the objective is to evaluate performance consistency across individual scenes. The selected aggregation method should always be documented when reporting results.

The Dice coefficient, also known as the Sørensen-Dice coefficient, measures the similarity between two segmentation regions. It is widely used in medical image segmentation and other applications involving relatively small foreground regions. The Dice coefficient compares twice the intersection of the predicted and ground truth regions with the sum of their individual sizes. This formulation emphasizes the overlap between the two regions and provides a normalized similarity score.

The Dice coefficient ranges from zero to one. A value of one represents perfect agreement between the predicted and ground truth masks, while zero represents no overlap. Dice is particularly useful when the segmentation target occupies a small fraction of the image because it does not directly reward correct background classification. This makes it less vulnerable than Pixel Accuracy to situations where a model predicts the dominant background category while missing the foreground object.

The relationship between Dice and IoU is mathematically defined. For a single binary segmentation region, Dice can be calculated from IoU using the relationship that Dice equals twice IoU divided by one plus IoU. Conversely, IoU can be derived from Dice by dividing Dice by two minus Dice. Both metrics evaluate region overlap, but their numerical scales differ. For the same segmentation result, the Dice value is generally higher than the corresponding IoU value.

Although Dice and IoU are closely related, their practical interpretations are not identical. Dice gives relatively greater numerical emphasis to the intersection compared with the combined region sizes, while IoU uses the union as its denominator. This difference affects how scores are distributed, especially when overlap is relatively low. Both metrics are useful for evaluating segmentation quality, and selecting one as the primary metric should depend on the application and established evaluation standards.

For binary segmentation, the Dice coefficient is commonly calculated using the same True Positive, False Positive, and False Negative values used in IoU. True Positive contributes twice to the numerator, while False Positive and False Negative contribute to the denominator. This structure means that both incorrect inclusion and missed foreground pixels reduce the Dice score. True Negative does not directly contribute to the standard Dice calculation.

The Dice coefficient is also closely related to the F1-score used in classification. In binary classification, the F1-score is the harmonic mean of precision and recall. When applied to pixel-level binary segmentation, this formulation becomes equivalent to the Dice coefficient under the standard definitions. Therefore, Dice can be interpreted as a measure that balances the model\'s ability to identify target pixels with its ability to avoid incorrectly labeling background pixels as foreground.

Precision measures the proportion of predicted foreground pixels that actually belong to the target region. Recall measures the proportion of ground truth foreground pixels that the model successfully identifies. A model with high precision produces relatively few false-positive pixels, while a model with high recall misses relatively few actual foreground pixels. Dice combines these two characteristics into a single measure of segmentation performance.

The distinction between precision and recall is particularly important in practical segmentation systems. In medical imaging, high recall may be essential when missing a small lesion could have serious consequences. In industrial inspection, the desired balance depends on the cost of missed defects and unnecessary rejection decisions. Dice provides a combined measure, but separate precision and recall values are still necessary to understand the specific error patterns behind the final score.

In multiclass segmentation, Dice can be calculated separately for each class and then averaged. This is commonly called macro-averaged Dice. Each class receives equal weight regardless of its pixel frequency. Another approach calculates Dice over the aggregated counts of all classes, producing a micro-averaged result. Macro and micro averaging can produce substantially different scores when the dataset contains rare categories or highly unequal class distributions.

Weighted Dice is another aggregation approach in which each class receives a weight based on its frequency or operational importance. This allows evaluation to reflect application-specific priorities. However, weighting should be documented carefully because it changes the interpretation of the final score. When comparing models, all candidates should be evaluated using the same class definitions, weighting rules, and aggregation methods.

Pixel Accuracy, mIoU, and Dice provide complementary information rather than interchangeable measurements. Pixel Accuracy emphasizes overall pixel classification correctness, mIoU emphasizes class-level spatial overlap, and Dice emphasizes the similarity between predicted and actual regions. A model may achieve high Pixel Accuracy but low mIoU when it performs poorly on small classes. It may also achieve a strong Dice score for the foreground while producing inconsistent performance across individual semantic categories.

The choice of evaluation metric should reflect the characteristics of the target dataset and the intended operational use. For road scene understanding, mIoU is commonly used because a model must distinguish multiple semantic categories across the scene. In medical imaging, Dice is frequently emphasized because anatomical structures and lesions may occupy relatively small regions. In industrial defect inspection, IoU and Dice are useful for evaluating defect area overlap, while precision and recall help quantify the consequences of false alarms and missed defects.

For robotic perception and Physical AI, segmentation metrics must be interpreted in relation to downstream spatial tasks. A mask with a high IoU may still have boundary errors that affect grasp point estimation or geometric measurements. Similarly, high Pixel Accuracy does not guarantee reliable obstacle identification when dangerous objects occupy only a small image area. Evaluation should therefore consider object-level separation, boundary quality, small-object performance, and the reliability of spatial representations.

Boundary accuracy can be especially important when segmentation outputs are used for geometric measurement. IoU and Dice summarize region overlap but do not explicitly describe where boundary errors occur. A small displacement along a long, thin object boundary may produce a significant geometric error even when the overall overlap score remains relatively high. Boundary-specific metrics, such as Boundary IoU or contour-based distance measures, can provide additional information about these errors.

Evaluation protocols must also define how ignored pixels and invalid annotations are treated. Some segmentation datasets contain uncertain regions, unlabeled pixels, or areas that are intentionally excluded from evaluation. These regions should not contribute to the confusion matrix or metric calculations. If ignored regions are handled inconsistently, comparisons between different models or experiments may become unreliable. Reproducible evaluation requires explicit rules for valid pixels, background categories, and absent classes.

Prediction thresholds also influence segmentation metrics. In binary segmentation, the network generally produces a probability for each pixel, which must be converted into a binary mask using a threshold. A threshold of 0.5 is a common default, but it is not necessarily optimal for every application. Lower thresholds generally increase recall while potentially reducing precision, whereas higher thresholds generally increase precision while potentially reducing recall.

Threshold selection should be performed using validation data rather than the final test dataset. A threshold can be selected to maximize Dice, IoU, F1-score, or another application-specific objective. In safety-sensitive systems, it may be more appropriate to prioritize recall or maintain a minimum detection sensitivity. The selected threshold must then remain fixed during final test evaluation to prevent information leakage and overly optimistic performance estimates.

For multiclass segmentation, the predicted class is generally selected using the maximum probability across classes. This argmax operation produces a discrete semantic mask. Although this approach is straightforward, it does not provide a direct mechanism for adjusting individual class decision thresholds. Some applications may require class-specific decision rules, particularly when certain categories are more important or have different error costs.

A reliable segmentation evaluation pipeline should calculate metrics from the same predictions and ground truth annotations under consistent preprocessing conditions. Input resizing, mask interpolation, image cropping, ignored-region handling, and class mapping must be identical across experiments. Ground truth masks should use appropriate categorical interpolation, and prediction masks should be mapped back to the evaluation resolution when necessary. These details can significantly influence reported Pixel Accuracy, mIoU, and Dice values.

The confusion matrix is a useful foundation for calculating all three metrics. It records the number of pixels assigned to each predicted class for every ground truth class. Diagonal entries represent correctly classified pixels, while off-diagonal entries represent classification errors. From this matrix, class-wise True Positive, False Positive, and False Negative values can be derived. Using a common confusion matrix ensures that the evaluation metrics are internally consistent.

When comparing segmentation architectures, evaluation should include both aggregate and class-specific results. A single mIoU or Dice value provides a useful summary, but it may hide poor performance on important categories. Reporting class-wise IoU, Dice, precision, and recall reveals whether a model struggles with small objects, visually similar classes, or difficult environmental conditions. This analysis is especially valuable when comparing U-Net, SegNet, DeepLab, and modern transformer-based segmentation architectures.

In industrial inspection, metric selection should be connected to the physical meaning of the segmentation output. If the objective is to estimate the damaged surface area, IoU and Dice provide useful measures of region agreement. If the system must detect every small crack, recall and small-object sensitivity may be more important. If false alarms cause unnecessary product rejection, precision should also be emphasized. A comprehensive evaluation should therefore connect statistical metrics with actual inspection requirements.

In Physical AI systems, segmentation evaluation should extend beyond isolated image-level accuracy. Perception outputs may be used by navigation, manipulation, motion planning, and environmental interaction modules. A small segmentation error can propagate into downstream geometric calculations and control decisions. Evaluating the consistency of masks across consecutive frames, the stability of object boundaries, and the reliability of small obstacle recognition can therefore provide important additional evidence of system performance.

Ultimately, Pixel Accuracy, mIoU, and Dice form a complementary foundation for evaluating image segmentation models. Pixel Accuracy measures the overall correctness of pixel classification, mIoU evaluates the average spatial overlap across semantic categories, and Dice measures the similarity between predicted and ground truth regions. Their mathematical relationships explain why they often move in similar directions while still revealing different aspects of segmentation quality.

A robust segmentation evaluation strategy should not depend on a single metric. Instead, it should combine Pixel Accuracy, class-wise IoU, mIoU, Dice, precision, recall, and boundary-related measurements according to the application. Consistent evaluation protocols, appropriate handling of class imbalance, and transparent threshold selection are essential for meaningful model comparisons. These principles provide a reliable foundation for developing segmentation systems for medical imaging, industrial inspection, robotics, autonomous systems, and Physical AI.

픽셀 정확도(Pixel Accuracy), 평균 교집합 대비 합집합(mean Intersection over Union, mIoU) 및 Dice 계수(Dice Coefficient)는 이미지 분할 모델의 성능을 측정하는 데 사용되는 세 가지 기본적인 평가 지표이다. 이 지표들은 올바르게 분류된 픽셀의 비율, 예측 영역과 정답 영역 사이의 공간적 중첩 정도, 분할된 객체 사이의 일치도 등 예측 품질의 서로 다른 측면을 정량화한다. 이들의 수학적 정의와 실제적인 특성을 이해하는 것은 U-Net, SegNet, DeepLab 및 최신 인스턴스 분할 네트워크와 같은 CNN 기반 분할 아키텍처를 평가하는 데 필수적이다.

이미지 분할(Image Segmentation)은 기존 이미지 분류(Image Classification)와 달리 모델이 모든 유효 픽셀에 범주를 할당해야 한다. 따라서 평가에서는 예측된 범주가 올바른지뿐만 아니라 예측된 공간 영역이 실제 객체와 얼마나 정확하게 일치하는지도 고려해야 한다. 모델이 대부분의 픽셀을 올바르게 분류하더라도 작지만 중요한 전경 영역을 식별하지 못할 수 있다. 따라서 분할 성능을 신뢰성 있게 이해하려면 여러 가지 상호 보완적인 평가 지표가 필요하다.

픽셀 정확도(Pixel Accuracy)는 이미지 또는 데이터셋에서 평가된 전체 픽셀 중 올바르게 분류된 픽셀의 비율을 측정한다. 올바르게 예측된 픽셀의 수를 평가 대상 전체 픽셀 수로 나누어 계산한다. 다중 클래스 분할(Multiclass Segmentation)에서는 예측된 클래스가 정답 클래스와 일치할 때 해당 픽셀을 올바르게 분류된 것으로 간주한다. 이 지표는 전반적인 픽셀 수준의 분류 성능을 직관적으로 측정하며 계산도 간단하다.

정확하게 분류된 배경 픽셀이 많은 분할 모델에서는 픽셀 정확도가 오해를 불러일으킬 수 있다. 배경이 이미지의 98%를 차지하고 결함이 2%만 차지하는 산업 검사 이미지를 생각해 보자. 모든 픽셀을 배경으로 분류하는 모델은 결함을 전혀 탐지하지 못하더라도 98%의 픽셀 정확도를 달성한다. 이 사례는 전경과 배경 사이의 불균형이 큰 데이터셋을 평가할 때 픽셀 정확도만으로는 충분하지 않다는 점을 보여준다.

픽셀 정확도는 시맨틱 범주의 분포가 비교적 균형을 이루고 전체적인 픽셀 분류의 정확성이 중요한 경우 특히 유용하다. 모델 개발 과정에서 기본적인 진단 지표로 활용할 수도 있다. 그러나 일반적으로 IoU와 Dice와 같은 영역 기반 지표와 함께 보고해야 한다. 희소 결함, 작은 객체 또는 안전에 중요한 영역을 다루는 응용 분야에서는 픽셀 정확도를 분할 품질의 주요 판단 기준으로 해석해서는 안 된다.

평균 픽셀 정확도(Mean Pixel Accuracy)는 각 시맨틱 클래스의 정확도를 개별적으로 계산한 다음 그 결과의 평균을 구하는 관련 지표이다. 전역 픽셀 정확도(Global Pixel Accuracy)와 달리 특정 지배적 클래스가 최종 점수를 완전히 결정하는 것을 방지한다. 예를 들어 도로, 차량, 보행자 및 건물 범주의 정확도를 각각 계산한 후 산술평균을 구할 수 있다. 이를 통해 클래스별 예측 성능을 더욱 균형 있게 파악할 수 있다.

교집합 대비 합집합(Intersection over Union, IoU)은 자카드 지수(Jaccard Index)라고도 하며, 예측된 분할 영역과 이에 대응하는 정답 영역 사이의 중첩 정도를 측정한다. 두 영역의 교집합을 합집합으로 나누어 계산한다. 교집합은 대상 영역으로 올바르게 할당된 픽셀을 나타내며, 합집합은 예측 영역 또는 정답 영역 중 어느 하나에 속하는 모든 픽셀을 포함한다. 따라서 IoU는 공간적 일치도를 직접 평가한다.

IoU 값의 범위는 0에서 1까지이며, 0은 중첩이 전혀 없음을 나타내고 1은 완벽하게 일치함을 나타낸다. IoU가 높을수록 예측된 분할 영역이 실제 대상 영역과 더욱 정확하게 일치한다는 것을 의미한다. 픽셀 정확도와 달리 IoU는 올바르게 예측된 전경 픽셀뿐만 아니라 잘못 포함되거나 누락된 영역으로 인한 오류도 명시적으로 고려한다. 따라서 객체 경계와 전경 분할 품질을 평가하는 데 특히 유용하다.

IoU는 혼동 행렬(Confusion Matrix)의 참 양성(True Positive), 거짓 양성(False Positive) 및 거짓 음성(False Negative) 구성 요소를 통해 이해할 수 있다. 참 양성은 대상 클래스에 속하는 것으로 올바르게 식별된 픽셀을 나타낸다. 거짓 양성은 대상 픽셀로 잘못 분류된 배경 픽셀을 나타낸다. 거짓 음성은 모델이 식별하지 못한 실제 대상 픽셀을 나타낸다. 참 음성(True Negative)은 표준 IoU 공식에 직접 포함되지 않으므로 넓은 배경 영역이 평가에 미치는 영향을 줄인다.

이진 분할(Binary Segmentation)에서 IoU는 참 양성을 참 양성, 거짓 양성 및 거짓 음성의 합으로 나누어 전경 클래스에 대해 독립적으로 계산한다. 이러한 공식은 과분할(Over-segmentation)과 미분할(Under-segmentation) 모두에 민감하게 반응한다. 예측 영역이 실제 객체보다 크면 거짓 양성 픽셀이 증가한다. 반대로 예측 영역이 실제 객체보다 작으면 거짓 음성 픽셀이 증가한다. 두 상황 모두 최종 IoU 점수를 낮춘다.

다중 클래스 시맨틱 분할에서는 일반적으로 각 클래스에 대해 IoU를 독립적으로 계산한다. 각 클래스는 대상 범주로 취급하고 나머지 모든 범주는 비대상 범주로 취급한다. 이렇게 계산된 클래스별 IoU 값은 모델이 각 시맨틱 영역을 얼마나 정확하게 식별하는지 보여준다. 이는 서로 다른 시각적 특성과 공간적 분포를 가진 여러 객체 범주를 구분해야 하는 분할 시스템에서 특히 중요하다.

평균 교집합 대비 합집합(mean Intersection over Union, mIoU)은 평가 대상 모든 클래스의 IoU 값을 산술평균하여 계산한다. 이 평균 계산에서는 각 클래스가 일반적으로 동일한 중요도를 가지며, 해당 클래스가 차지하는 픽셀 수와는 관계가 없다. 이러한 특성은 데이터셋에 상당한 클래스 불균형이 존재할 때 전역 픽셀 정확도보다 mIoU를 더욱 유용하게 만든다. 작은 비율을 차지하는 범주라도 중요도가 높다면 최종 점수에 영향을 줄 수 있다.

mIoU를 계산하려면 평가에 포함할 클래스를 명확하게 정의해야 한다. 일부 데이터셋에는 배경 범주, 무시 영역(Ignored Region) 또는 모든 평가 샘플에 나타나지 않는 클래스가 포함되어 있다. 정답 픽셀도 없고 예측 픽셀도 없는 클래스의 경우 분모가 0이 되어 IoU가 정의되지 않을 수 있다. 평가 구현에서는 일반적으로 유효하지 않은 클래스를 평균에서 제외하거나 명시적으로 문서화된 규칙을 적용하는 방식으로 이러한 상황을 처리해야 한다.

이미지와 데이터셋 전체에 걸쳐 IoU를 집계하는 방법에는 여러 가지가 있다. 한 가지 방법은 전체 평가 데이터셋에 대한 혼동 행렬을 계산한 다음 누적된 집계값을 사용하여 각 클래스의 IoU를 계산하는 것이다. 이 방법은 일반적으로 데이터셋 수준 집계(Dataset-level Aggregation) 또는 전역 집계(Global Aggregation)라고 한다. 다른 방법은 각 이미지에 대해 독립적으로 IoU를 계산한 후 그 결과의 평균을 구하는 것이다. 이미지마다 픽셀 분포가 다르기 때문에 이 두 가지 방법은 서로 다른 결과를 생성할 수 있다.

데이터셋 수준 mIoU는 전체 데이터셋에서 일관된 클래스 수준 평가를 제공하기 때문에 시맨틱 분할 벤치마크에서 널리 사용된다. 픽셀 수가 매우 적은 이미지가 픽셀 수가 많은 이미지와 동일한 전체 가중치를 갖는 것을 방지한다. 그러나 개별 장면에서의 성능 일관성을 평가하려는 경우에는 이미지 수준 평균(Image-level Averaging)도 유용할 수 있다. 결과를 보고할 때는 선택한 집계 방법을 항상 명시해야 한다.

Dice 계수(Dice Coefficient)는 쇠렌센-Dice 계수(Sørensen-Dice Coefficient)라고도 하며, 두 분할 영역 사이의 유사도를 측정한다. 의료 영상 분할과 전경 영역이 상대적으로 작은 기타 응용 분야에서 널리 사용된다. Dice 계수는 예측 영역과 정답 영역의 교집합에 2를 곱한 값을 두 영역의 개별 크기 합과 비교한다. 이러한 공식은 두 영역 사이의 중첩을 강조하며 정규화된 유사도 점수를 제공한다.

Dice 계수의 범위는 0에서 1까지이다. 1은 예측 마스크와 정답 마스크가 완벽하게 일치함을 나타내며, 0은 중첩이 전혀 없음을 나타낸다. Dice는 분할 대상이 이미지에서 차지하는 비율이 작은 경우 특히 유용하다. 올바르게 분류된 배경을 직접적으로 보상하지 않기 때문이다. 이러한 특성으로 인해 모델이 지배적인 배경 범주만 예측하고 전경 객체를 놓치는 상황에서 픽셀 정확도보다 영향을 적게 받는다.

Dice 계수와 IoU 사이에는 수학적으로 정의된 관계가 있다. 하나의 이진 분할 영역에서 Dice는 IoU의 두 배를 1과 IoU의 합으로 나누어 계산할 수 있다. 반대로 IoU는 Dice를 2에서 Dice를 뺀 값으로 나누어 구할 수 있다. 두 지표 모두 영역 중첩을 평가하지만 수치적 범위와 분포는 서로 다르다. 동일한 분할 결과에 대해서는 일반적으로 Dice 값이 이에 대응하는 IoU 값보다 높게 나타난다.

Dice와 IoU는 밀접한 관계가 있지만 실제적인 해석은 동일하지 않다. Dice는 결합된 영역 크기와 비교할 때 교집합에 상대적으로 더 큰 수치적 비중을 부여하는 반면, IoU는 합집합을 분모로 사용한다. 이러한 차이는 특히 중첩이 상대적으로 낮은 경우 점수 분포에 영향을 미친다. 두 지표 모두 분할 품질을 평가하는 데 유용하며, 어느 지표를 주요 평가 기준으로 선택할지는 응용 분야와 확립된 평가 표준에 따라 결정해야 한다.

이진 분할에서 Dice 계수는 일반적으로 IoU와 동일한 참 양성, 거짓 양성 및 거짓 음성 값을 사용하여 계산한다. 참 양성은 분자에 두 배로 반영되며, 거짓 양성과 거짓 음성은 분모에 포함된다. 이러한 구조는 잘못 포함된 픽셀과 누락된 전경 픽셀 모두 Dice 점수를 감소시킨다는 것을 의미한다. 참 음성은 표준 Dice 계산에 직접 기여하지 않는다.

Dice 계수는 분류에서 사용하는 F1 점수(F1-score)와도 밀접한 관련이 있다. 이진 분류에서 F1 점수는 정밀도(Precision)와 재현율(Recall)의 조화평균(Harmonic Mean)이다. 이를 픽셀 수준의 이진 분할에 적용하면 표준적인 정의에 따라 Dice 계수와 동일한 결과를 얻는다. 따라서 Dice는 모델이 대상 픽셀을 식별하는 능력과 배경 픽셀을 전경으로 잘못 분류하지 않는 능력 사이의 균형을 측정하는 지표로 해석할 수 있다.

정밀도(Precision)는 예측된 전경 픽셀 중 실제로 대상 영역에 속하는 픽셀의 비율을 측정한다. 재현율(Recall)은 정답 전경 픽셀 중 모델이 성공적으로 식별한 픽셀의 비율을 측정한다. 정밀도가 높은 모델은 거짓 양성 픽셀이 상대적으로 적으며, 재현율이 높은 모델은 실제 전경 픽셀을 놓치는 경우가 상대적으로 적다. Dice는 이 두 가지 특성을 하나의 분할 성능 지표로 결합한다.

정밀도와 재현율의 차이는 실제 분할 시스템에서 특히 중요하다. 의료 영상에서는 작은 병변을 놓치는 것이 심각한 결과를 초래할 수 있으므로 높은 재현율이 필수적일 수 있다. 산업 검사에서는 결함을 놓치는 비용과 불필요한 제품 불합격 판정의 비용에 따라 원하는 균형이 달라진다. Dice는 두 특성을 결합한 측정값을 제공하지만 최종 점수의 구체적인 오류 패턴을 이해하려면 정밀도와 재현율을 별도로 확인해야 한다.

다중 클래스 분할에서는 각 클래스에 대해 Dice를 독립적으로 계산한 후 평균을 구할 수 있다. 이를 일반적으로 매크로 평균 Dice(Macro-averaged Dice)라고 한다. 각 클래스는 픽셀 빈도와 관계없이 동일한 가중치를 부여받는다. 또 다른 접근 방식은 모든 클래스의 집계된 값을 사용하여 Dice를 계산하는 것으로, 이를 마이크로 평균(Micro-averaged) 결과라고 한다. 데이터셋에 희소 범주가 포함되어 있거나 클래스별 분포 차이가 매우 큰 경우 매크로 평균과 마이크로 평균은 상당히 다른 점수를 생성할 수 있다.

가중 Dice(Weighted Dice)는 각 클래스의 빈도 또는 운영상 중요도에 따라 가중치를 부여하는 또 다른 집계 방법이다. 이를 통해 응용 분야별 우선순위를 평가에 반영할 수 있다. 그러나 가중치 적용은 최종 점수의 해석을 변경하므로 신중하게 문서화해야 한다. 모델을 비교할 때는 모든 모델에 동일한 클래스 정의, 가중치 규칙 및 집계 방법을 적용해야 한다.

픽셀 정확도, mIoU 및 Dice는 서로 대체할 수 있는 측정값이 아니라 상호 보완적인 정보를 제공한다. 픽셀 정확도는 전체 픽셀 분류의 정확성에 중점을 두고, mIoU는 클래스별 공간적 중첩을 강조하며, Dice는 예측 영역과 실제 영역 사이의 유사도를 측정한다. 모델이 높은 픽셀 정확도를 달성하면서도 작은 클래스에 대한 성능이 낮아 mIoU가 낮을 수 있다. 또한 전경 영역에 대해 높은 Dice 점수를 얻더라도 개별 시맨틱 범주 전체에서 일관된 성능을 보이지 못할 수 있다.

평가 지표의 선택은 대상 데이터셋의 특성과 실제 운영 목적을 반영해야 한다. 도로 장면 이해(Road Scene Understanding)에서는 모델이 장면 전체에서 여러 시맨틱 범주를 구분해야 하므로 mIoU가 일반적으로 사용된다. 의료 영상에서는 해부학적 구조와 병변이 상대적으로 작은 영역을 차지할 수 있기 때문에 Dice가 자주 강조된다. 산업 결함 검사에서는 IoU와 Dice가 결함 영역의 중첩을 평가하는 데 유용하며, 정밀도와 재현율은 거짓 경보와 결함 누락의 결과를 정량화하는 데 도움이 된다.

로봇 인식(Robotic Perception)과 피지컬 AI(Physical AI)에서는 분할 지표를 후속 공간 작업과 관련하여 해석해야 한다. IoU가 높은 마스크라도 파지 지점 추정이나 기하학적 측정에 영향을 주는 경계 오류가 존재할 수 있다. 마찬가지로 픽셀 정확도가 높다고 해서 위험한 객체가 이미지에서 작은 영역만 차지하는 경우에도 장애물을 신뢰성 있게 식별한다는 보장은 없다. 따라서 평가는 객체 수준의 분리, 경계 품질, 작은 객체에 대한 성능 및 공간 표현의 신뢰성도 고려해야 한다.

분할 결과를 기하학적 측정에 활용하는 경우 경계 정확도(Boundary Accuracy)가 특히 중요할 수 있다. IoU와 Dice는 영역 중첩을 요약하지만 경계 오류가 정확히 어디에서 발생하는지는 명시적으로 설명하지 않는다. 길고 가느다란 객체의 경계를 따라 작은 위치 이동이 발생하면 전체 중첩 점수는 비교적 높게 유지되더라도 상당한 기하학적 오차가 발생할 수 있다. Boundary IoU 또는 윤곽선 기반 거리 측정값(Contour-based Distance Measure)과 같은 경계 전용 지표는 이러한 오류에 대한 추가적인 정보를 제공할 수 있다.

평가 프로토콜은 무시 픽셀(Ignored Pixel)과 유효하지 않은 어노테이션을 처리하는 방법도 정의해야 한다. 일부 분할 데이터셋에는 불확실한 영역, 레이블이 지정되지 않은 픽셀 또는 의도적으로 평가에서 제외된 영역이 포함되어 있다. 이러한 영역은 혼동 행렬이나 지표 계산에 포함되어서는 안 된다. 무시 영역을 일관되지 않게 처리하면 서로 다른 모델이나 실험 간의 비교가 신뢰성을 잃을 수 있다. 재현 가능한 평가를 위해서는 유효 픽셀, 배경 범주 및 존재하지 않는 클래스에 대한 명시적인 규칙이 필요하다.

예측 임계값(Prediction Threshold)도 분할 지표에 영향을 미친다. 이진 분할에서는 네트워크가 일반적으로 각 픽셀에 대한 확률을 생성하며, 이를 임계값을 사용하여 이진 마스크로 변환해야 한다. 0.5는 일반적인 기본값이지만 모든 응용 분야에서 반드시 최적의 값은 아니다. 일반적으로 임계값을 낮추면 재현율이 높아지는 대신 정밀도가 낮아질 수 있으며, 임계값을 높이면 정밀도가 높아지는 대신 재현율이 낮아질 수 있다.

임계값 선택은 최종 테스트 데이터셋이 아니라 검증 데이터(Validation Data)를 사용하여 수행해야 한다. Dice, IoU, F1 점수 또는 응용 분야별 목적 함수를 최대화하도록 임계값을 선택할 수 있다. 안전이 중요한 시스템에서는 재현율을 우선하거나 최소 탐지 민감도를 유지하는 것이 더 적절할 수 있다. 최종 테스트 평가에서는 정보 누출(Information Leakage)과 지나치게 낙관적인 성능 추정을 방지하기 위해 선택한 임계값을 고정해야 한다.

다중 클래스 분할에서는 일반적으로 클래스별 최대 확률을 사용하여 예측 클래스를 선택한다. 이러한 아그맥스(Argmax) 연산은 이산적인 시맨틱 마스크를 생성한다. 이 방법은 간단하지만 개별 클래스의 결정 임계값을 직접 조정하는 기능은 제공하지 않는다. 특정 범주가 더 중요하거나 오류 비용이 서로 다른 경우에는 클래스별 의사결정 규칙(Class-specific Decision Rule)이 필요한 응용 분야도 있다.

신뢰성 있는 분할 평가 파이프라인은 일관된 전처리 조건에서 동일한 예측 결과와 정답 어노테이션을 사용하여 지표를 계산해야 한다. 입력 크기 조정, 마스크 보간, 이미지 크롭, 무시 영역 처리 및 클래스 매핑은 모든 실험에서 동일해야 한다. 정답 마스크에는 적절한 범주형 보간법을 사용해야 하며, 필요한 경우 예측 마스크를 평가 해상도로 다시 변환해야 한다. 이러한 세부 사항은 보고되는 픽셀 정확도, mIoU 및 Dice 값에 상당한 영향을 줄 수 있다.

혼동 행렬(Confusion Matrix)은 세 가지 지표를 모두 계산하는 데 유용한 기반이다. 혼동 행렬은 각 정답 클래스에 대해 예측된 각 클래스로 할당된 픽셀 수를 기록한다. 대각선에 있는 값은 올바르게 분류된 픽셀을 나타내며, 대각선 외부의 값은 분류 오류를 나타낸다. 이 행렬에서 클래스별 참 양성, 거짓 양성 및 거짓 음성 값을 도출할 수 있다. 공통된 혼동 행렬을 사용하면 평가 지표 사이의 내부적인 일관성을 유지할 수 있다.

분할 아키텍처를 비교할 때는 전체 집계 결과와 클래스별 결과를 모두 포함해야 한다. 단일 mIoU 또는 Dice 값은 유용한 요약 정보를 제공하지만 중요한 범주에서 발생하는 낮은 성능을 감출 수 있다. 클래스별 IoU, Dice, 정밀도 및 재현율을 보고하면 작은 객체, 시각적으로 유사한 클래스 또는 어려운 환경 조건에서 모델이 어떤 문제를 겪는지 파악할 수 있다. 이러한 분석은 U-Net, SegNet, DeepLab 및 최신 트랜스포머 기반 분할 아키텍처(Transformer-based Segmentation Architecture)를 비교할 때 특히 유용하다.

산업 검사에서는 지표의 선택을 분할 출력의 물리적 의미와 연결해야 한다. 손상된 표면적을 추정하는 것이 목적이라면 IoU와 Dice가 영역 일치도를 측정하는 데 유용하다. 모든 작은 균열을 탐지해야 하는 시스템에서는 재현율과 작은 객체에 대한 민감도가 더 중요할 수 있다. 거짓 경보가 불필요한 제품 폐기를 초래한다면 정밀도도 강조해야 한다. 따라서 포괄적인 평가는 통계적 지표를 실제 검사 요구사항과 연결해야 한다.

피지컬 AI(Physical AI) 시스템에서는 분할 평가가 개별 이미지 수준의 정확도를 넘어 확장되어야 한다. 인식 출력은 내비게이션, 조작, 모션 계획(Motion Planning) 및 환경 상호작용 모듈에서 사용될 수 있다. 작은 분할 오류도 후속 기하학적 계산과 제어 의사결정으로 전파될 수 있다. 따라서 연속된 프레임에서 마스크의 일관성, 객체 경계의 안정성 및 작은 장애물 인식의 신뢰성을 평가하면 시스템 성능에 대한 중요한 추가 정보를 얻을 수 있다.

궁극적으로 픽셀 정확도, mIoU 및 Dice는 이미지 분할 모델을 평가하기 위한 상호 보완적인 기반을 형성한다. 픽셀 정확도는 전체 픽셀 분류의 정확성을 측정하고, mIoU는 시맨틱 범주 전체의 평균적인 공간 중첩을 평가하며, Dice는 예측 영역과 정답 영역 사이의 유사도를 측정한다. 이들의 수학적 관계는 서로 비슷한 방향으로 변화하는 경우가 많으면서도 분할 품질의 서로 다른 측면을 보여주는 이유를 설명한다.

강건한 분할 평가 전략(Robust Segmentation Evaluation Strategy)은 단일 지표에 의존해서는 안 된다. 대신 응용 분야에 따라 픽셀 정확도, 클래스별 IoU, mIoU, Dice, 정밀도, 재현율 및 경계 관련 측정값을 결합해야 한다. 일관된 평가 프로토콜, 클래스 불균형에 대한 적절한 처리 및 투명한 임계값 선택은 의미 있는 모델 비교를 위해 필수적이다. 이러한 원칙은 의료 영상, 산업 검사, 로보틱스, 자율 시스템 및 피지컬 AI를 위한 신뢰성 있는 분할 시스템을 개발하는 데 중요한 기반을 제공한다.

## 11.07 Industrial Defect Segmentation [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Industrial defect segmentation is an important application of CNN-based image segmentation that focuses on identifying and precisely locating defective regions within manufactured products, materials, and industrial surfaces. Unlike conventional image classification, which determines whether an entire image contains a defect, segmentation assigns a category to individual pixels. This enables inspection systems to identify the exact shape, size, location, and spatial distribution of defects, providing more detailed information for automated quality control and manufacturing process optimization.

Modern manufacturing environments require increasingly reliable inspection systems because product quality directly affects safety, operational efficiency, production costs, and customer satisfaction. Traditional manual inspection depends heavily on human experience and may produce inconsistent results under high production volumes. Industrial defect segmentation provides a foundation for automated visual inspection by combining image acquisition, deep learning, pixel-level classification, and quantitative defect analysis into a unified processing pipeline.

Industrial defects can appear in many different forms depending on the manufacturing process and inspected material. Common examples include scratches, cracks, dents, holes, stains, contamination, corrosion, missing components, surface irregularities, and coating defects. Some defects occupy large and clearly visible regions, while others are extremely small, thin, or visually similar to normal surface patterns. A segmentation model must therefore learn both general visual characteristics and subtle spatial differences that distinguish defective regions from acceptable products.

The central objective of industrial defect segmentation is to produce a pixel-level representation of defective areas. Each pixel is classified as belonging to a defect category or a normal background category. More advanced systems may distinguish multiple defect types, such as scratches, cracks, stains, and deformation. This detailed representation allows downstream systems to calculate defect dimensions, estimate affected surface areas, determine defect severity, and support automated inspection decisions.

Industrial defect segmentation differs from ordinary semantic segmentation because the visual characteristics of defects are often highly inconsistent. A scratch may be represented by a narrow, elongated structure, while corrosion may appear as an irregular region with complex internal textures. A crack may contain discontinuous segments, and contamination may resemble normal material variations. Consequently, segmentation models must be robust to changes in defect geometry, illumination, material appearance, and imaging conditions.

One of the most important challenges is the limited availability of defect samples. Manufacturing processes are designed to produce acceptable products, meaning that defective examples may represent only a small fraction of the collected dataset. Some defect types may occur very rarely, while certain dangerous or expensive failures may be difficult to reproduce intentionally. This creates a significant class imbalance between normal and defective regions and makes conventional supervised learning more challenging.

Industrial segmentation systems commonly use supervised learning based on images and pixel-level annotations. Each training image is associated with a ground truth mask that identifies the location and category of every annotated defect. The model learns to transform input images into corresponding segmentation masks by minimizing the difference between predictions and annotations. The quality and consistency of these annotations directly influence the accuracy and reliability of the resulting model.

Creating high-quality defect annotations requires careful consideration of boundary definitions and labeling policies. Some defects have clear visual boundaries, while others gradually blend into surrounding material. For example, a stain may have an irregular transition between the affected and unaffected surface. Annotation guidelines should define how uncertain boundaries, partially visible defects, overlapping defects, and extremely small regions are treated. Consistent annotation practices are essential for reliable model training and evaluation.

Industrial image acquisition is another fundamental component of defect segmentation. Camera resolution, lens selection, working distance, illumination, exposure time, and sensor characteristics influence the information available to the model. Small defects may become invisible when the imaging resolution is insufficient. Motion blur can remove thin structures, while reflections and uneven illumination may introduce visual patterns that resemble defects. Therefore, image acquisition must be designed around the physical characteristics of the target defects.

Lighting conditions are particularly important in industrial inspection. Different surface materials reflect light in different ways, and defects may become visible only under specific illumination directions. Metallic surfaces can produce strong reflections, transparent materials may create complex optical distortions, and textured surfaces may contain natural variations that resemble damage. Diffuse lighting, directional illumination, dark-field illumination, and structured lighting can be selected according to the inspection requirements.

Image preprocessing helps improve the consistency of industrial inspection data. Common operations include image resizing, normalization, contrast adjustment, noise reduction, and region-of-interest extraction. These operations can reduce unnecessary variation and focus the model on relevant inspection areas. However, preprocessing must preserve defect information. Excessive smoothing or aggressive resizing may remove small cracks, scratches, and other fine structures that are essential for accurate segmentation.

Region of Interest (ROI) extraction is especially useful when the inspection target occupies a known portion of the image. By restricting processing to the relevant product or surface region, the system can reduce computational requirements and minimize interference from irrelevant background areas. ROI extraction also allows the segmentation model to operate at a higher effective resolution within the target region, which can improve the detection of small defects.

CNN architectures provide the feature extraction capabilities required for industrial defect segmentation. Early convolutional layers learn low-level features such as edges, gradients, and local textures. Deeper layers capture more abstract representations related to defect patterns, material structures, and contextual relationships. A successful segmentation architecture must combine these hierarchical representations while preserving enough spatial information to reconstruct precise defect boundaries.

U-Net is one of the most widely used architectures for industrial and medical image segmentation. Its encoder-decoder structure allows the network to extract increasingly abstract features while progressively restoring spatial resolution. Skip connections transfer high-resolution features from the encoder to corresponding decoder stages. This combination of contextual information and fine spatial details is particularly useful for detecting small cracks, scratches, and irregular surface defects.

Feature Pyramid Networks can further improve segmentation performance by combining features from multiple spatial resolutions. Industrial defects may vary significantly in size, and a model must recognize both small local abnormalities and larger damaged regions. Multiscale feature fusion allows the network to combine fine-grained spatial information with broader contextual representations. This is especially valuable when defects appear at different scales within the same production line.

DeepLab-based architectures provide another approach by using dilated convolutions and Atrous Spatial Pyramid Pooling. Dilated convolutions expand the receptive field without requiring equivalent reductions in feature map resolution. Atrous Spatial Pyramid Pooling processes features using multiple dilation rates, allowing the network to capture information at different spatial scales. These mechanisms can help distinguish defects that require both local texture analysis and broader contextual understanding.

The choice of segmentation architecture should reflect the characteristics of the manufacturing application. U-Net may be suitable when precise localization and limited training data are important. DeepLab may be advantageous when defects exhibit substantial scale variation and require broader contextual analysis. Lightweight architectures may be more appropriate for high-speed production environments where inference latency and hardware resources are tightly constrained. Architecture selection should therefore consider accuracy, processing speed, memory consumption, and deployment requirements together.

Industrial defect segmentation generally begins with binary segmentation, in which each pixel is classified as either normal or defective. This approach is useful when the primary objective is to identify the presence and spatial extent of any unacceptable surface condition. More advanced systems use multiclass segmentation to distinguish different defect categories. The selected formulation depends on whether the manufacturing process requires simple defect localization or detailed classification of defect types.

Binary segmentation is often easier to train because it requires only two pixel categories. However, combining all defect types into one category may hide important differences in their physical characteristics. A thin crack, a large dent, and a contamination region may require different inspection rules and corrective actions. Multiclass segmentation provides more detailed information but requires sufficiently representative annotations for each defect category.

Instance segmentation becomes relevant when multiple individual defects must be distinguished within the same image. For example, a metal surface may contain several independent scratches or contamination spots. Semantic segmentation identifies all defective pixels but does not necessarily distinguish separate defect instances. Instance segmentation generates an individual mask for each defect, enabling the system to count defects, measure each region independently, and associate defect information with specific product locations.

The selection of segmentation loss functions has a substantial influence on industrial defect detection performance. Binary Cross-Entropy and Categorical Cross-Entropy provide pixel-level classification objectives. However, severe class imbalance can cause the model to favor the normal background category. Weighted Cross-Entropy increases the contribution of rare defect pixels, while Dice Loss and IoU-based losses encourage stronger spatial overlap between predicted and annotated defect regions.

Dice Loss is particularly useful when defects occupy only a small portion of the inspected surface. It emphasizes the overlap between predicted and ground truth regions rather than allowing large background regions to dominate the optimization objective. Focal Loss can further emphasize difficult pixels that the model frequently misclassifies. Combining cross-entropy with Dice or Focal Loss often provides a practical balance between stable pixel-level learning and improved sensitivity to rare defect regions.

Boundary-aware losses may also be important when defect dimensions must be measured accurately. A segmentation mask that identifies the general location of a crack but produces an inaccurate boundary may lead to incorrect width or length measurements. Boundary Loss and related geometric objectives can encourage the model to align predicted contours more closely with actual defect boundaries. This is particularly relevant when inspection decisions depend on dimensional tolerances.

Data augmentation is an essential strategy for improving model generalization when industrial defect datasets are limited. Geometric transformations such as rotation, translation, flipping, and scaling can expose the model to different defect orientations and positions. Photometric transformations such as brightness adjustment, contrast variation, and color perturbation can simulate changes in illumination and sensor response. All transformations must preserve the correspondence between the original image and its segmentation mask.

Synthetic defect generation can supplement real industrial datasets when naturally occurring defects are rare. Artificial scratches, cracks, stains, holes, or contamination patterns can be introduced into normal surface images to increase training diversity. More advanced approaches may use procedural generation, texture synthesis, or generative models to produce realistic defect appearances. However, synthetic samples must be validated carefully because unrealistic patterns can introduce a gap between training data and actual production conditions.

The distinction between synthetic and real defect data is particularly important for industrial deployment. A model trained primarily on artificial defects may learn generation artifacts rather than the physical characteristics of actual defects. This can result in strong performance on synthetic validation data but poor generalization to real manufacturing images. Therefore, synthetic data should complement representative real samples rather than replace them entirely. Evaluation must include defects captured under actual production conditions.

Unsupervised and semi-supervised learning can provide additional solutions when pixel-level defect annotations are expensive. Unsupervised anomaly detection models learn the normal appearance of acceptable products and identify regions that deviate from the learned representation. Autoencoders, feature-based anomaly detection, and memory-bank methods can support this process. Although these approaches do not always produce precise defect boundaries directly, their anomaly maps can serve as useful initial localization signals.

Semi-supervised learning combines a relatively small set of annotated images with a larger collection of unlabeled industrial images. The model can learn from labeled examples while using pseudo-labels or consistency regularization to exploit additional data. This approach can reduce annotation costs and improve adaptation to changing manufacturing conditions. However, incorrect pseudo-labels may reinforce model errors, so confidence filtering and iterative validation are important.

Evaluation of industrial defect segmentation requires metrics that reflect both pixel-level accuracy and the practical quality of detected defect regions. Pixel Accuracy measures the proportion of correctly classified pixels, but it can be misleading when normal surface pixels dominate the dataset. Intersection over Union (IoU) measures the overlap between predicted and ground truth defect regions. Dice Coefficient provides another overlap-based measurement that is particularly useful for small defect areas.

Mean Intersection over Union (mIoU) is useful when the model must distinguish multiple defect categories. It calculates IoU independently for each class and averages the results. Class-wise Precision and Recall provide additional information about false alarms and missed defects. In industrial inspection, these error types have different operational consequences. A false negative may allow a defective product to pass inspection, while a false positive may cause an acceptable product to be unnecessarily rejected.

Boundary metrics can provide further insight when defect dimensions are important. Boundary IoU, Hausdorff Distance, and Average Surface Distance can evaluate the geometric alignment of predicted and actual contours. These metrics are especially useful for thin cracks, narrow scratches, and irregular defects whose boundaries determine whether a product satisfies manufacturing tolerances. A model with high region overlap may still require improvement if its predicted contours are geometrically inaccurate.

Object-level evaluation is also important when the inspection system must detect individual defects rather than simply classify pixels. Detection Recall measures how many actual defect instances are successfully identified, while False Positives per Image measures the frequency of unnecessary detections. Object-level precision and recall can reveal failure patterns that are hidden by pixel-level metrics. Combining pixel-level and object-level evaluation provides a more complete assessment of industrial segmentation quality.

Industrial segmentation models should be evaluated using datasets that represent the actual manufacturing environment. Variations in product batches, material suppliers, machine settings, lighting conditions, camera positions, and production speeds can influence visual appearance. A random image-level split may produce overly optimistic results when images from the same production batch appear in both training and testing sets. Separating data by production batch, time period, or physical product group can provide a more realistic estimate of generalization.

Real-time performance is another critical requirement for automated inspection. A production line may operate at a fixed conveyor speed, requiring each image to be processed before the next product reaches the inspection point. The total inference pipeline includes image acquisition, preprocessing, neural network execution, post-processing, and decision communication. Measuring only the neural network\'s execution time may underestimate the actual processing latency.

Model optimization can improve industrial deployment efficiency. Mixed-precision inference reduces numerical precision where appropriate and can increase throughput on compatible GPUs. Quantization can reduce model size and computational requirements, while pruning may remove redundant parameters. TensorRT and ONNX Runtime can optimize model execution on supported hardware. These techniques should be validated to ensure that improvements in speed do not significantly reduce small-defect sensitivity or segmentation boundary quality.

Industrial deployment also requires consideration of hardware reliability and environmental conditions. Cameras and computing devices may operate under vibration, temperature variation, dust, humidity, and electromagnetic interference. The inspection system must maintain stable image acquisition and predictable processing behavior under these conditions. Appropriate enclosure design, thermal management, camera mounting, illumination control, and industrial communication interfaces are therefore part of the complete segmentation solution.

The output of a defect segmentation model must be translated into meaningful inspection decisions. A predicted mask can be used to calculate defect area, length, width, position, and distance from critical product boundaries. These measurements can then be compared with predefined quality thresholds. A system may accept a product when all defect measurements remain within permitted limits, request additional inspection when uncertainty is high, or reject a product when a critical defect exceeds the allowed tolerance.

Defect severity classification can extend pixel-level segmentation into a more comprehensive quality assessment framework. Two products may contain defects with similar areas but different operational significance. A small crack near a load-bearing region may be more serious than a larger cosmetic stain. Therefore, defect evaluation should consider not only geometric size but also defect category, location, orientation, depth when measurable, and the function of the inspected component.

Uncertainty estimation is valuable when segmentation predictions are ambiguous. Low-confidence regions may indicate unusual defect appearances, insufficient training data, image degradation, or disagreement between model predictions. The system can use uncertainty thresholds to request human review or trigger a secondary inspection process. This approach is particularly useful when incorrect automatic acceptance or rejection decisions carry significant financial or safety consequences.

Model drift is another important issue in long-term industrial operation. Changes in raw materials, surface finishing, production equipment, camera configuration, or illumination may alter the visual distribution of inspection images. A model that performs well during initial deployment may gradually lose accuracy as manufacturing conditions change. Continuous monitoring of prediction distributions, defect detection rates, false alarms, and inspection outcomes can help identify performance degradation.

A practical industrial defect segmentation system should support a complete model lifecycle. Training data must be versioned, annotations must be traceable, model configurations must be reproducible, and evaluation results must be recorded. Newly discovered defect patterns should be incorporated into controlled retraining processes. Updated models should be validated against representative historical and recent production data before deployment. This process reduces the risk of introducing unexpected inspection failures.

Human-in-the-loop inspection provides an effective mechanism for improving system reliability. When the model encounters uncertain or unusual defects, inspection personnel can review the predicted masks and correct inaccurate annotations. These reviewed samples can become additional training data. Over time, the system can improve its recognition of previously unseen defect patterns while maintaining human oversight for critical quality decisions.

In robotic manufacturing environments, industrial defect segmentation can be integrated with robotic manipulation and automated sorting. A robot may identify a defective component, estimate its position, and remove it from the production flow. Segmentation masks can support object localization and spatial measurement, while camera calibration and depth sensing provide three-dimensional information. This integration connects visual defect recognition with physical actions in the manufacturing environment.

Within Physical AI systems, industrial defect segmentation can serve as a perception component that connects sensor observations with inspection, planning, and action. Edge computing devices can perform local inference near production equipment, while on-premises infrastructure aggregates inspection results across machines or production cells. Cloud-based systems can analyze historical defect patterns, compare production performance, and support broader quality optimization. This distributed architecture enables inspection intelligence to operate at different levels of the manufacturing system.

The selection of an industrial defect segmentation architecture should ultimately reflect the relationship between defect characteristics, inspection requirements, available data, and deployment constraints. High-resolution U-Net models may be appropriate for fine-grained surface defects, while multiscale architectures can better accommodate substantial variation in defect size. Lightweight networks may be preferred for high-speed edge inspection, whereas more powerful models can be deployed when processing resources are available. No single architecture is optimal for every manufacturing environment.

Industrial defect segmentation represents a significant transition from image-level quality classification toward precise, spatially aware inspection. By identifying the exact location and shape of defects, segmentation models provide information that supports measurement, severity assessment, traceability, and automated corrective actions. Their effectiveness depends not only on network architecture but also on image acquisition, annotation quality, data diversity, loss function design, evaluation methodology, and deployment engineering.

Ultimately, industrial defect segmentation is more than a pixel classification task. It is an integrated perception capability that transforms manufacturing images into actionable quality information. When combined with reliable cameras, appropriate illumination, robust CNN architectures, quantitative evaluation, edge inference, and production data management, it can form an important foundation for intelligent manufacturing, autonomous inspection, robotic quality control, and Physical AI-based industrial systems.

산업 결함 분할(Industrial Defect Segmentation)은 제조 제품, 소재 및 산업용 표면에서 결함이 발생한 영역을 식별하고 정밀하게 위치를 파악하는 데 중점을 두는 CNN 기반 이미지 분할(Image Segmentation)의 중요한 응용 분야이다. 이미지 전체에 결함이 존재하는지를 판단하는 기존 이미지 분류(Image Classification)와 달리, 분할은 개별 픽셀에 범주를 할당한다. 이를 통해 검사 시스템은 결함의 정확한 형태, 크기, 위치 및 공간적 분포를 식별할 수 있으며, 자동화된 품질 관리와 제조 공정 최적화를 위한 더욱 상세한 정보를 제공한다.

현대 제조 환경에서는 제품 품질이 안전성, 운영 효율성, 생산 비용 및 고객 만족도에 직접적인 영향을 미치기 때문에 더욱 신뢰성 높은 검사 시스템이 요구된다. 기존의 수동 검사는 작업자의 경험에 크게 의존하며, 높은 생산량에서는 일관되지 않은 결과를 발생시킬 수 있다. 산업 결함 분할은 이미지 획득, 딥러닝, 픽셀 수준 분류 및 정량적 결함 분석을 하나의 통합된 처리 파이프라인으로 결합하여 자동화된 시각 검사의 기반을 제공한다.

산업 결함은 제조 공정과 검사 대상 소재에 따라 매우 다양한 형태로 나타날 수 있다. 일반적인 사례에는 스크래치(Scratch), 균열(Crack), 움푹 들어간 자국(Dent), 구멍(Hole), 얼룩(Stain), 오염(Contamination), 부식(Corrosion), 부품 누락(Missing Component), 표면 불균일(Surface Irregularity) 및 코팅 결함(Coating Defect)이 포함된다. 일부 결함은 크고 명확하게 보이는 영역을 차지하지만, 다른 결함은 극히 작거나 가늘며 정상적인 표면 패턴과 시각적으로 유사할 수 있다. 따라서 분할 모델은 결함의 일반적인 시각적 특성뿐만 아니라 정상 표면과 결함 영역을 구분하는 미세한 공간적 차이도 학습해야 한다.

산업 결함 분할의 핵심 목표는 결함 영역에 대한 픽셀 수준의 표현을 생성하는 것이다. 각 픽셀은 결함 범주 또는 정상 배경 범주에 속하는 것으로 분류된다. 고급 시스템에서는 스크래치, 균열, 얼룩 및 변형과 같은 여러 결함 유형을 구분할 수 있다. 이러한 상세한 표현을 통해 후속 시스템은 결함의 크기를 계산하고, 영향을 받은 표면적을 추정하며, 결함의 심각도를 판단하고, 자동화된 검사 의사결정을 지원할 수 있다.

산업 결함 분할은 결함의 시각적 특성이 일관되지 않은 경우가 많다는 점에서 일반적인 시맨틱 분할(Semantic Segmentation)과 차이가 있다. 스크래치는 좁고 길게 뻗은 구조로 나타날 수 있지만, 부식은 복잡한 내부 질감을 가진 불규칙한 영역으로 나타날 수 있다. 균열은 불연속적인 부분으로 구성될 수 있으며, 오염은 정상적인 소재의 표면 변화와 유사하게 보일 수 있다. 따라서 분할 모델은 결함의 기하학적 형태, 조명, 소재의 외관 및 영상 획득 조건 변화에 강건해야 한다.

가장 중요한 과제 중 하나는 결함 샘플의 제한적인 확보이다. 제조 공정은 정상 제품을 생산하도록 설계되므로, 결함이 있는 샘플은 수집된 데이터셋에서 매우 작은 비율만 차지할 수 있다. 일부 결함 유형은 발생 빈도가 매우 낮으며, 위험하거나 비용이 많이 발생하는 특정 결함은 의도적으로 재현하기 어려울 수 있다. 이로 인해 정상 영역과 결함 영역 사이에 심각한 클래스 불균형(Class Imbalance)이 발생하며 기존 지도학습(Supervised Learning)을 더욱 어렵게 만든다.

산업용 분할 시스템은 일반적으로 이미지와 픽셀 수준의 어노테이션을 기반으로 하는 지도학습을 사용한다. 각 학습 이미지에는 어노테이션된 모든 결함의 위치와 범주를 식별하는 정답 마스크(Ground Truth Mask)가 연결된다. 모델은 예측 결과와 어노테이션 사이의 차이를 최소화하면서 입력 이미지를 해당 분할 마스크로 변환하는 방법을 학습한다. 이러한 어노테이션의 품질과 일관성은 최종 모델의 정확도와 신뢰성에 직접적인 영향을 미친다.

고품질 결함 어노테이션을 생성하려면 경계 정의와 레이블링 정책을 신중하게 고려해야 한다. 일부 결함은 시각적으로 명확한 경계를 가지지만, 다른 결함은 주변 소재와 점진적으로 혼합될 수 있다. 예를 들어 얼룩은 영향을 받은 표면과 영향을 받지 않은 표면 사이의 전환이 불규칙할 수 있다. 어노테이션 지침은 불확실한 경계, 부분적으로 보이는 결함, 중첩된 결함 및 극도로 작은 영역을 어떻게 처리할지 정의해야 한다. 일관된 어노테이션 관행은 신뢰성 있는 모델 학습과 평가에 필수적이다.

산업용 이미지 획득(Image Acquisition)은 결함 분할의 또 다른 기본 구성 요소이다. 카메라 해상도, 렌즈 선택, 작업 거리, 조명, 노출 시간 및 센서 특성은 모델이 활용할 수 있는 정보에 영향을 미친다. 영상 해상도가 충분하지 않으면 작은 결함이 보이지 않을 수 있다. 모션 블러(Motion Blur)는 가느다란 구조를 제거할 수 있으며, 반사와 불균일한 조명은 결함과 유사한 시각적 패턴을 발생시킬 수 있다. 따라서 이미지 획득 시스템은 대상 결함의 물리적 특성을 고려하여 설계해야 한다.

조명 조건은 산업 검사에서 특히 중요하다. 서로 다른 표면 소재는 빛을 서로 다른 방식으로 반사하며, 특정 방향에서 조명을 비출 때만 결함이 드러날 수 있다. 금속 표면은 강한 반사를 발생시킬 수 있고, 투명 소재는 복잡한 광학적 왜곡을 만들 수 있으며, 질감이 있는 표면은 손상과 유사한 자연적인 변화를 포함할 수 있다. 검사 요구사항에 따라 확산 조명(Diffuse Lighting), 방향성 조명(Directional Illumination), 다크필드 조명(Dark-field Illumination) 및 구조광(Structured Lighting)을 선택할 수 있다.

이미지 전처리(Image Preprocessing)는 산업 검사 데이터의 일관성을 향상시키는 데 도움이 된다. 일반적인 연산에는 이미지 크기 조정, 정규화(Normalization), 대비 조정, 노이즈 제거 및 관심 영역 추출이 포함된다. 이러한 연산은 불필요한 변동을 줄이고 모델이 관련 검사 영역에 집중하도록 할 수 있다. 그러나 전처리는 결함 정보를 보존해야 한다. 과도한 스무딩이나 공격적인 크기 조정은 정확한 분할에 필수적인 작은 균열, 스크래치 및 기타 미세 구조를 제거할 수 있다.

관심 영역(Region of Interest, ROI) 추출은 검사 대상이 이미지에서 차지하는 위치가 알려져 있는 경우 특히 유용하다. 관련 제품이나 표면 영역으로 처리를 제한하면 계산 요구사항을 줄이고 관련성이 없는 배경 영역의 간섭을 최소화할 수 있다. ROI 추출을 사용하면 모델이 대상 영역 내에서 실질적으로 더 높은 해상도로 작동할 수 있으므로 작은 결함의 탐지 성능을 향상시킬 수 있다.

CNN 아키텍처는 산업 결함 분할에 필요한 특징 추출 능력을 제공한다. 초기 합성곱 계층은 경계, 기울기 및 국소 질감과 같은 저수준 특징(Low-level Feature)을 학습한다. 더 깊은 계층은 결함 패턴, 소재 구조 및 문맥적 관계와 관련된 추상적인 표현을 포착한다. 성공적인 분할 아키텍처는 이러한 계층적 표현을 결합하는 동시에 정밀한 결함 경계를 복원할 수 있을 만큼 충분한 공간 정보를 보존해야 한다.

U-Net은 산업 및 의료 영상 분할에서 가장 널리 사용되는 아키텍처 중 하나이다. 인코더-디코더 구조(Encoder-Decoder Architecture)를 통해 네트워크는 점점 더 추상적인 특징을 추출하면서 공간 해상도를 점진적으로 복원할 수 있다. 스킵 연결(Skip Connection)은 인코더의 고해상도 특징을 대응하는 디코더 단계로 전달한다. 문맥 정보와 세밀한 공간 정보를 결합하는 이러한 구조는 작은 균열, 스크래치 및 불규칙한 표면 결함을 탐지하는 데 특히 유용하다.

특징 피라미드 네트워크(Feature Pyramid Network)는 서로 다른 공간 해상도의 특징을 결합하여 분할 성능을 더욱 향상시킬 수 있다. 산업 결함은 크기가 크게 달라질 수 있으므로 모델은 작은 국소 이상과 넓은 손상 영역을 모두 인식해야 한다. 다중 스케일 특징 융합(Multiscale Feature Fusion)을 사용하면 네트워크가 세밀한 공간 정보와 더 넓은 문맥적 표현을 결합할 수 있다. 이는 동일한 생산 라인에서 서로 다른 크기의 결함이 나타나는 경우 특히 유용하다.

DeepLab 기반 아키텍처는 확장 합성곱(Dilated Convolution)과 아트러스 공간 피라미드 풀링(Atrous Spatial Pyramid Pooling)을 사용하는 또 다른 접근 방식이다. 확장 합성곱은 특징 맵 해상도를 그에 상응하는 수준으로 감소시키지 않고 수용 영역(Receptive Field)을 확장한다. 아트러스 공간 피라미드 풀링은 여러 확장률을 사용하여 특징을 처리함으로써 서로 다른 공간적 스케일의 정보를 포착할 수 있도록 한다. 이러한 메커니즘은 국소적인 질감 분석과 더 넓은 문맥적 이해가 모두 필요한 결함을 구분하는 데 도움이 된다.

분할 아키텍처의 선택은 제조 응용 분야의 특성을 반영해야 한다. U-Net은 정밀한 위치 추정과 제한된 학습 데이터가 중요한 경우 적합할 수 있다. DeepLab은 결함의 크기 변화가 크고 더 넓은 문맥 분석이 필요한 경우 유리할 수 있다. 경량 아키텍처(Lightweight Architecture)는 추론 지연 시간과 하드웨어 자원이 엄격하게 제한되는 고속 생산 환경에 더 적합할 수 있다. 따라서 아키텍처 선택 시 정확도, 처리 속도, 메모리 사용량 및 배포 요구사항을 함께 고려해야 한다.

산업 결함 분할은 일반적으로 각 픽셀을 정상 또는 결함으로 분류하는 이진 분할(Binary Segmentation)부터 시작한다. 이 접근 방식은 허용할 수 없는 표면 상태의 존재 여부와 공간적 범위를 식별하는 것이 주요 목표인 경우 유용하다. 더 고급화된 시스템은 여러 결함 범주를 구분하기 위해 다중 클래스 분할(Multiclass Segmentation)을 사용한다. 어떤 방식을 선택할지는 제조 공정에서 단순한 결함 위치 추정이 필요한지, 아니면 결함 유형에 대한 상세한 분류가 필요한지에 따라 달라진다.

이진 분할은 두 개의 픽셀 범주만 필요하므로 일반적으로 학습하기가 더 쉽다. 그러나 모든 결함 유형을 하나의 범주로 통합하면 결함의 물리적 특성에서 중요한 차이가 사라질 수 있다. 가느다란 균열, 넓은 함몰 및 오염 영역은 서로 다른 검사 규칙과 시정 조치를 요구할 수 있다. 다중 클래스 분할은 더 상세한 정보를 제공하지만 각 결함 범주에 대해 충분히 대표성 있는 어노테이션이 필요하다.

동일한 이미지에서 여러 개의 개별 결함을 구분해야 하는 경우 인스턴스 분할(Instance Segmentation)이 중요해진다. 예를 들어 금속 표면에는 서로 독립적인 여러 개의 스크래치나 오염 지점이 존재할 수 있다. 시맨틱 분할은 모든 결함 픽셀을 식별하지만 서로 분리된 결함 인스턴스를 반드시 구분하지는 않는다. 인스턴스 분할은 각 결함에 대해 개별 마스크를 생성하므로 시스템이 결함을 계수하고, 각 영역을 독립적으로 측정하며, 결함 정보를 특정 제품 위치와 연결할 수 있도록 한다.

분할 손실 함수(Segmentation Loss Function)의 선택은 산업 결함 탐지 성능에 상당한 영향을 미친다. 이진 교차 엔트로피(Binary Cross-Entropy)와 범주형 교차 엔트로피(Categorical Cross-Entropy)는 픽셀 수준의 분류 목적 함수를 제공한다. 그러나 심각한 클래스 불균형으로 인해 모델이 정상 배경 범주를 선호할 수 있다. 가중 교차 엔트로피(Weighted Cross-Entropy)는 희소한 결함 픽셀의 기여도를 높이며, Dice 손실(Dice Loss)과 IoU 기반 손실(IoU-based Loss)은 예측된 결함 영역과 어노테이션된 결함 영역 사이의 공간적 중첩을 향상시키도록 유도한다.

Dice 손실은 검사 대상 표면에서 결함이 차지하는 영역이 매우 작은 경우 특히 유용하다. 넓은 배경 영역이 최적화 목적을 지배하도록 허용하는 대신 예측 영역과 정답 영역 사이의 중첩을 강조한다. 포컬 손실(Focal Loss)은 모델이 자주 잘못 분류하는 어려운 픽셀을 더욱 강조할 수 있다. 교차 엔트로피를 Dice 손실 또는 포컬 손실과 결합하면 안정적인 픽셀 수준 학습과 희소 결함 영역에 대한 향상된 민감도 사이에서 실용적인 균형을 제공할 수 있다.

결함의 크기를 정확하게 측정해야 하는 경우 경계 인식 손실(Boundary-aware Loss)도 중요할 수 있다. 균열의 대략적인 위치를 식별하더라도 부정확한 경계를 생성하는 분할 마스크는 잘못된 폭 또는 길이 측정으로 이어질 수 있다. 경계 손실(Boundary Loss)과 관련 기하학적 목적 함수는 예측된 윤곽이 실제 결함 경계에 더욱 가깝게 정렬되도록 유도할 수 있다. 이는 검사 결과가 치수 공차(Dimensional Tolerance)에 따라 결정되는 경우 특히 중요하다.

데이터 증강(Data Augmentation)은 산업 결함 데이터셋이 제한적인 상황에서 모델의 일반화 성능을 향상시키는 필수적인 전략이다. 회전, 이동, 반전 및 크기 조정과 같은 기하학적 변환은 모델이 서로 다른 방향과 위치의 결함을 학습하도록 할 수 있다. 밝기 조정, 대비 변화 및 색상 변형과 같은 광도 변환(Photometric Transformation)은 조명과 센서 응답의 변화를 모사할 수 있다. 모든 변환은 원본 이미지와 분할 마스크 사이의 대응 관계를 보존해야 한다.

자연적으로 발생하는 결함이 드문 경우 합성 결함 생성(Synthetic Defect Generation)을 통해 실제 산업 데이터셋을 보완할 수 있다. 정상적인 표면 이미지에 인공적인 스크래치, 균열, 얼룩, 구멍 또는 오염 패턴을 추가하여 학습 데이터의 다양성을 높일 수 있다. 더욱 발전된 접근 방식에서는 절차적 생성(Procedural Generation), 질감 합성(Texture Synthesis) 또는 생성 모델(Generative Model)을 사용하여 현실적인 결함 외관을 생성할 수 있다. 그러나 비현실적인 패턴이 실제 생산 조건과 학습 데이터 사이의 차이를 발생시킬 수 있으므로 합성 샘플을 신중하게 검증해야 한다.

합성 결함 데이터와 실제 결함 데이터의 차이는 산업 배포에서 특히 중요하다. 주로 인공적으로 생성된 결함으로 학습한 모델은 실제 결함의 물리적 특성보다 생성 과정에서 발생한 인위적인 패턴을 학습할 수 있다. 이로 인해 합성 검증 데이터에서는 우수한 성능을 보이지만 실제 제조 이미지에서는 일반화 성능이 낮아질 수 있다. 따라서 합성 데이터는 대표성 있는 실제 샘플을 완전히 대체하기보다는 보완하는 용도로 사용해야 한다. 평가는 실제 생산 환경에서 획득한 결함을 반드시 포함해야 한다.

비지도학습(Unsupervised Learning)과 준지도학습(Semi-supervised Learning)은 픽셀 수준 결함 어노테이션의 비용이 높은 경우 추가적인 해결책을 제공할 수 있다. 비지도 이상 탐지(Unsupervised Anomaly Detection) 모델은 정상 제품의 외관을 학습하고 학습된 표현에서 벗어나는 영역을 식별한다. 오토인코더(Autoencoder), 특징 기반 이상 탐지(Feature-based Anomaly Detection) 및 메모리 뱅크(Memory Bank) 방식은 이러한 과정을 지원할 수 있다. 이러한 접근 방식이 항상 정확한 결함 경계를 직접 생성하는 것은 아니지만, 이상 영역 맵(Anomaly Map)은 유용한 초기 위치 추정 신호로 활용할 수 있다.

준지도학습은 상대적으로 적은 수의 어노테이션 이미지와 더 많은 양의 레이블이 없는 산업용 이미지를 결합한다. 모델은 레이블이 지정된 샘플을 통해 학습하는 동시에 의사 레이블(Pseudo-label) 또는 일관성 정규화(Consistency Regularization)를 사용하여 추가 데이터를 활용할 수 있다. 이러한 접근 방식은 어노테이션 비용을 줄이고 변화하는 제조 조건에 대한 적응력을 향상시킬 수 있다. 그러나 잘못된 의사 레이블은 모델의 오류를 강화할 수 있으므로 신뢰도 필터링과 반복적인 검증이 중요하다.

산업 결함 분할의 평가는 픽셀 수준의 정확도와 탐지된 결함 영역의 실제 품질을 모두 반영하는 지표를 필요로 한다. 픽셀 정확도(Pixel Accuracy)는 올바르게 분류된 픽셀의 비율을 측정하지만, 정상 표면 픽셀이 데이터셋의 대부분을 차지하면 오해를 불러일으킬 수 있다. 교집합 대비 합집합(Intersection over Union, IoU)은 예측된 결함 영역과 정답 결함 영역 사이의 중첩을 측정한다. Dice 계수(Dice Coefficient)는 특히 작은 결함 영역을 평가하는 데 유용한 또 다른 중첩 기반 측정값을 제공한다.

평균 교집합 대비 합집합(mean Intersection over Union, mIoU)은 모델이 여러 결함 범주를 구분해야 하는 경우 유용하다. 각 클래스의 IoU를 독립적으로 계산한 후 평균을 구한다. 클래스별 정밀도(Class-wise Precision)와 재현율(Recall)은 거짓 경보와 결함 누락에 대한 추가 정보를 제공한다. 산업 검사에서는 이러한 오류 유형이 서로 다른 운영상의 결과를 초래한다. 거짓 음성(False Negative)은 결함이 있는 제품이 검사를 통과하도록 만들 수 있으며, 거짓 양성(False Positive)은 정상 제품이 불필요하게 불합격 처리되도록 할 수 있다.

결함의 치수가 중요한 경우 경계 지표(Boundary Metric)는 추가적인 정보를 제공할 수 있다. Boundary IoU, 하우스도르프 거리(Hausdorff Distance) 및 평균 표면 거리(Average Surface Distance)는 예측된 윤곽과 실제 윤곽 사이의 기하학적 정렬을 평가할 수 있다. 이러한 지표는 경계가 제조 공차 충족 여부를 결정하는 가느다란 균열, 좁은 스크래치 및 불규칙한 결함에 특히 유용하다. 영역 중첩 점수가 높은 모델이라도 예측 윤곽의 기하학적 정확도가 낮다면 추가적인 개선이 필요할 수 있다.

검사 시스템이 단순히 픽셀을 분류하는 것이 아니라 개별 결함을 탐지해야 하는 경우 객체 수준 평가(Object-level Evaluation)도 중요하다. 탐지 재현율(Detection Recall)은 실제 결함 인스턴스 중 성공적으로 식별된 비율을 측정하며, 이미지당 거짓 양성(False Positives per Image)은 불필요한 탐지가 발생하는 빈도를 측정한다. 객체 수준의 정밀도와 재현율은 픽셀 수준 지표에 가려질 수 있는 오류 패턴을 드러낼 수 있다. 픽셀 수준 평가와 객체 수준 평가를 결합하면 산업 분할 품질을 더욱 포괄적으로 판단할 수 있다.

산업 분할 모델은 실제 제조 환경을 대표하는 데이터셋을 사용하여 평가해야 한다. 제품 배치, 소재 공급업체, 기계 설정, 조명 조건, 카메라 위치 및 생산 속도의 변화는 시각적 외관에 영향을 미칠 수 있다. 동일한 생산 배치에서 촬영한 이미지가 학습 데이터와 테스트 데이터에 모두 포함되면 무작위 이미지 단위 분할(Random Image-level Split)은 지나치게 낙관적인 결과를 제공할 수 있다. 생산 배치, 기간 또는 실제 제품 그룹을 기준으로 데이터를 분리하면 일반화 성능을 더욱 현실적으로 추정할 수 있다.

실시간 성능(Real-time Performance)은 자동화된 검사에서 또 다른 핵심 요구사항이다. 생산 라인이 고정된 컨베이어 속도로 작동한다면 다음 제품이 검사 지점에 도달하기 전에 각 이미지를 처리해야 한다. 전체 추론 파이프라인에는 이미지 획득, 전처리, 신경망 실행, 후처리 및 의사결정 전달 과정이 포함된다. 신경망의 실행 시간만 측정하면 실제 처리 지연 시간을 과소평가할 수 있다.

모델 최적화(Model Optimization)는 산업 배포 효율성을 향상시킬 수 있다. 혼합 정밀도 추론(Mixed-precision Inference)은 적절한 경우 수치 정밀도를 낮추고 호환되는 GPU에서 처리량을 높일 수 있다. 양자화(Quantization)는 모델 크기와 계산 요구사항을 줄일 수 있으며, 가지치기(Pruning)는 중복된 파라미터를 제거할 수 있다. TensorRT와 ONNX Runtime은 지원되는 하드웨어에서 모델 실행을 최적화할 수 있다. 그러나 속도 향상이 작은 결함에 대한 민감도나 분할 경계 품질을 크게 저하시키지 않는지 검증해야 한다.

산업 배포에서는 하드웨어 신뢰성과 환경 조건도 고려해야 한다. 카메라와 컴퓨팅 장치는 진동, 온도 변화, 먼지, 습도 및 전자기 간섭이 발생하는 환경에서 작동할 수 있다. 검사 시스템은 이러한 조건에서도 안정적인 이미지 획득과 예측 가능한 처리 동작을 유지해야 한다. 따라서 적절한 외함 설계, 열 관리, 카메라 장착, 조명 제어 및 산업용 통신 인터페이스도 전체 분할 솔루션의 일부이다.

결함 분할 모델의 출력은 의미 있는 검사 의사결정으로 변환되어야 한다. 예측된 마스크를 사용하면 결함의 면적, 길이, 폭, 위치 및 중요 제품 경계로부터의 거리를 계산할 수 있다. 이러한 측정값은 사전에 정의된 품질 임계값과 비교할 수 있다. 모든 결함 측정값이 허용된 한계 이내라면 제품을 승인하고, 불확실성이 높으면 추가 검사를 요청하며, 중요한 결함이 허용 공차를 초과하면 제품을 불합격 처리할 수 있다.

결함 심각도 분류(Defect Severity Classification)는 픽셀 수준 분할을 더욱 포괄적인 품질 평가 프레임워크로 확장할 수 있다. 두 제품이 비슷한 면적의 결함을 포함하더라도 운영상 중요성은 서로 다를 수 있다. 하중을 지지하는 영역 근처의 작은 균열은 더 넓은 외관상 얼룩보다 심각할 수 있다. 따라서 결함 평가는 기하학적 크기뿐만 아니라 결함 범주, 위치, 방향, 측정 가능한 경우의 깊이 및 검사 대상 부품의 기능도 고려해야 한다.

불확실성 추정(Uncertainty Estimation)은 분할 예측이 모호한 경우 유용하다. 신뢰도가 낮은 영역은 비정상적인 결함 외관, 부족한 학습 데이터, 이미지 품질 저하 또는 모델 예측 사이의 불일치를 나타낼 수 있다. 시스템은 불확실성 임계값을 사용하여 사람의 검토를 요청하거나 2차 검사 프로세스를 실행할 수 있다. 이러한 접근 방식은 자동 승인 또는 불합격 판정의 오류가 상당한 재정적 또는 안전상 결과를 초래하는 경우 특히 유용하다.

모델 드리프트(Model Drift)는 장기간 산업 운영에서 중요한 또 다른 문제이다. 원자재, 표면 마감, 생산 장비, 카메라 구성 또는 조명의 변화는 검사 이미지의 시각적 분포를 변화시킬 수 있다. 초기 배포 시점에 우수한 성능을 보인 모델도 제조 조건이 바뀌면서 점차 정확도가 저하될 수 있다. 예측 분포, 결함 탐지율, 거짓 경보 및 검사 결과를 지속적으로 모니터링하면 성능 저하를 식별하는 데 도움이 된다.

실용적인 산업 결함 분할 시스템은 완전한 모델 생명주기(Model Lifecycle)를 지원해야 한다. 학습 데이터는 버전 관리되어야 하고, 어노테이션은 추적 가능해야 하며, 모델 구성은 재현 가능해야 하고, 평가 결과는 기록되어야 한다. 새롭게 발견된 결함 패턴은 통제된 재학습 프로세스에 포함해야 한다. 업데이트된 모델은 배포하기 전에 대표성 있는 과거 및 최근 생산 데이터에 대해 검증해야 한다. 이러한 프로세스는 예기치 않은 검사 실패를 도입할 위험을 줄여준다.

휴먼 인 더 루프 검사(Human-in-the-loop Inspection)는 시스템 신뢰성을 향상시키는 효과적인 메커니즘을 제공한다. 모델이 불확실하거나 비정상적인 결함을 만나면 검사 담당자가 예측된 마스크를 검토하고 부정확한 어노테이션을 수정할 수 있다. 이렇게 검토된 샘플은 추가 학습 데이터가 될 수 있다. 시간이 지남에 따라 시스템은 이전에 발견하지 못했던 결함 패턴에 대한 인식 능력을 향상시키면서 중요한 품질 의사결정에 대한 인간의 감독을 유지할 수 있다.

로봇 제조 환경에서 산업 결함 분할은 로봇 조작(Robotic Manipulation) 및 자동 분류(Automated Sorting)와 통합할 수 있다. 로봇은 결함이 있는 부품을 식별하고 위치를 추정한 다음 생산 흐름에서 해당 부품을 제거할 수 있다. 분할 마스크는 객체 위치 추정과 공간 측정을 지원하며, 카메라 보정(Camera Calibration)과 깊이 센싱(Depth Sensing)은 3차원 정보를 제공한다. 이러한 통합은 시각적 결함 인식을 제조 환경에서의 물리적 행동과 연결한다.

피지컬 AI(Physical AI) 시스템에서 산업 결함 분할은 센서 관측을 검사, 계획 및 행동과 연결하는 인식 구성 요소로 활용할 수 있다. 엣지 컴퓨팅 장치(Edge Computing Device)는 생산 장비 근처에서 로컬 추론을 수행할 수 있으며, 온프레미스 인프라(On-premises Infrastructure)는 여러 기계 또는 생산 셀에서 수집된 검사 결과를 통합할 수 있다. 클라우드 기반 시스템은 과거 결함 패턴을 분석하고 생산 성능을 비교하며 더 광범위한 품질 최적화를 지원할 수 있다. 이러한 분산 아키텍처를 통해 제조 시스템의 서로 다른 수준에서 검사 지능을 운영할 수 있다.

산업 결함 분할 아키텍처의 선택은 궁극적으로 결함 특성, 검사 요구사항, 가용 데이터 및 배포 제약 조건 사이의 관계를 반영해야 한다. 고해상도 U-Net 모델은 세밀한 표면 결함에 적합할 수 있으며, 다중 스케일 아키텍처는 결함 크기의 큰 변화를 더욱 효과적으로 처리할 수 있다. 고속 엣지 검사에서는 경량 네트워크가 선호될 수 있으며, 충분한 처리 자원을 사용할 수 있는 환경에서는 더욱 강력한 모델을 배포할 수 있다. 모든 제조 환경에 최적인 단일 아키텍처는 존재하지 않는다.

산업 결함 분할은 이미지 수준의 품질 분류에서 정밀하고 공간 정보를 인식하는 검사 방식으로 전환하는 중요한 발전을 나타낸다. 결함의 정확한 위치와 형태를 식별함으로써 분할 모델은 측정, 심각도 평가, 추적성 및 자동화된 시정 조치를 지원하는 정보를 제공한다. 이러한 모델의 효과는 신경망 아키텍처뿐만 아니라 이미지 획득, 어노테이션 품질, 데이터 다양성, 손실 함수 설계, 평가 방법론 및 배포 엔지니어링에도 달려 있다.

궁극적으로 산업 결함 분할은 단순한 픽셀 분류 작업 그 이상이다. 이는 제조 이미지를 실행 가능한 품질 정보로 변환하는 통합 인식 역량이다. 신뢰성 있는 카메라, 적절한 조명, 강건한 CNN 아키텍처, 정량적 평가, 엣지 추론 및 생산 데이터 관리를 결합하면 지능형 제조, 자율 검사, 로봇 기반 품질 관리 및 피지컬 AI 기반 산업 시스템을 위한 중요한 기반을 형성할 수 있다.
