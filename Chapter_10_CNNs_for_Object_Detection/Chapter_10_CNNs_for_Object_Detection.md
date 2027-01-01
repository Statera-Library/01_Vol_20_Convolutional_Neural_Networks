**Volume 20. Convolutional Neural Networks**


# 10. CNNs for Object Detection

## 10.00 Detection Problem Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Object detection is a fundamental computer vision task that aims to identify and localize individual objects within an image or video frame. Unlike image classification, which assigns semantic labels to an entire image, object detection determines both what objects are present and where they are located. This capability enables artificial intelligence systems to construct structured representations of complex visual environments.

The primary objective of object detection is to transform unstructured visual information into a collection of meaningful object-level predictions. Each detected object is typically represented by a class label, a bounding box, and a confidence score. These components describe the semantic identity, spatial location, and estimated reliability of the prediction, allowing subsequent processing systems to interpret visual observations.

Image classification generally produces a fixed-dimensional output corresponding to predefined categories. Object detection, however, must accommodate a variable number of objects with different positions, sizes, and appearances. An image may contain no relevant objects, a single object, or hundreds of overlapping instances. This variability makes object detection a more complex structured prediction problem than conventional classification.

The bounding box is the most widely used spatial representation in object detection. A rectangular bounding box can be defined using the coordinates of its upper-left and lower-right corners or through its center position, width, and height. Bounding boxes provide computationally efficient approximations of object locations, although they do not necessarily describe precise object boundaries or irregular geometric shapes.

Object detection combines classification and localization within a unified learning framework. Classification determines the semantic category associated with an object, while localization estimates its spatial coordinates. These tasks are closely related because accurate recognition often depends on identifying relevant spatial regions, while reliable localization requires distinguishing object features from surrounding background information.

Convolutional neural networks provide an effective foundation for object detection because they preserve spatial relationships while learning hierarchical visual representations. Early convolutional layers extract low-level features such as edges, gradients, and textures. Deeper layers progressively capture object components, geometric patterns, and semantic structures that support the recognition of increasingly complex visual entities.

Unlike conventional classification networks that frequently compress spatial information through global pooling, object detection networks must retain sufficient spatial resolution. Excessive downsampling can eliminate important localization information, particularly for small objects. Detection architectures therefore balance semantic abstraction with spatial precision by extracting and integrating feature maps from multiple stages of a convolutional network.

A typical modern CNN-based object detection architecture consists of a backbone, a neck, and a detection head. The backbone extracts hierarchical visual features from the input image. The neck integrates features across different spatial resolutions, while the detection head generates object classification and localization predictions. This modular organization supports flexible architectural design and systematic performance optimization.

Multi-scale feature representation is particularly important because objects can appear at substantially different sizes within the same image. A distant pedestrian may occupy only a few pixels, while a nearby vehicle may cover a significant portion of the visual field. Feature pyramid structures address this challenge by combining high-resolution spatial information with semantically rich representations from deeper convolutional layers.

Historically, object detection systems relied on sliding windows, handcrafted features, and conventional machine learning classifiers. Candidate image regions were evaluated using representations such as Haar-like features or Histograms of Oriented Gradients. Although these methods achieved practical results in constrained environments, their dependence on manually designed features limited their adaptability to diverse and complex visual conditions.

The introduction of region-based convolutional neural networks significantly improved detection performance by replacing handcrafted representations with learned visual features. R-CNN applied convolutional networks to candidate object regions, while Fast R-CNN improved computational efficiency through shared feature extraction. Faster R-CNN subsequently introduced a Region Proposal Network to generate candidate regions directly from learned features.

Two-stage object detectors generally separate candidate region generation from final classification and bounding box refinement. The first stage identifies regions that potentially contain objects, while the second stage evaluates and refines these proposals. This separation can support accurate localization and recognition, although additional processing stages may increase inference latency and computational complexity.

One-stage object detectors directly predict object categories and bounding box coordinates from image features without requiring a separate region proposal stage. Architectures such as the Single Shot MultiBox Detector, RetinaNet, and the YOLO family represent important developments in this approach. Their integrated prediction structures are particularly suitable for applications requiring efficient inference and real-time visual perception.

Anchor-based detection methods use predefined reference boxes with different scales and aspect ratios to guide bounding box prediction. During training, these reference boxes are associated with ground-truth objects according to spatial matching criteria. The network learns classification outputs and coordinate adjustments relative to the anchors, enabling the detection of objects with diverse geometric characteristics.

Anchor-free detection methods reduce dependence on predefined bounding box templates by directly predicting object centers, boundary distances, or other spatial representations. These approaches can simplify architectural configuration and reduce sensitivity to manually selected anchor parameters. However, effective assignment of training targets and accurate localization remain essential regardless of whether anchors are employed.

Object detection training typically requires annotated images containing object categories and corresponding bounding box coordinates. During training, predicted object candidates are associated with ground-truth instances through a target assignment mechanism. The quality and consistency of these annotations directly influence the ability of the model to learn reliable semantic representations and accurate spatial localization.

The training objective generally combines classification loss and bounding box regression loss, with some architectures incorporating an additional objectness or localization quality loss. Classification loss penalizes incorrect category predictions, while regression loss measures discrepancies between predicted and target bounding boxes. Balancing these objectives is essential because semantic accuracy and spatial precision must improve together.

Foreground-background imbalance represents a significant challenge in object detection. Most candidate locations within an image correspond to background regions rather than meaningful objects. Without appropriate training strategies, these abundant negative examples can dominate the optimization process. Techniques such as focal loss, balanced sampling, and adaptive target assignment help emphasize informative examples and difficult object instances.

During inference, conventional detection networks may generate multiple overlapping predictions for the same object. Non-Maximum Suppression is commonly applied to remove redundant bounding boxes by comparing confidence scores and spatial overlap. Appropriate suppression thresholds are important because excessive suppression can eliminate neighboring objects, while insufficient suppression can produce duplicate detections and inaccurate object counts.

Transformer-based detection architectures introduce an alternative formulation of the detection problem. Detection Transformer, commonly known as DETR, combines image feature extraction with attention mechanisms and set-based prediction. Its bipartite matching objective encourages unique object predictions and removes the need for conventional Non-Maximum Suppression in the original architecture, although many DETR variants retain CNN-based feature backbones.

Evaluating object detection requires metrics that account for both classification correctness and localization accuracy. Intersection over Union measures the overlapping area between predicted and ground-truth bounding boxes relative to their combined area. A prediction is generally considered a correct detection when its category matches the target and its spatial overlap satisfies the specified evaluation threshold.

Precision and recall describe complementary aspects of detection performance. Precision measures the proportion of reported detections that correspond to valid objects, while recall measures the proportion of ground-truth objects successfully detected. Adjusting the confidence threshold changes the balance between these metrics, making threshold selection an important consideration in practical detection systems.

Average Precision summarizes detection performance across a precision-recall relationship for a particular object category under a specified evaluation protocol. Mean Average Precision aggregates Average Precision values across object categories and, in some benchmarks, multiple Intersection over Union thresholds. These metrics provide standardized foundations for comparing detection architectures and evaluating localization quality.

Real-world object detection must address environmental variability, including illumination changes, motion blur, occlusion, background complexity, and differences in camera viewpoints. Small objects, densely packed instances, and visually similar categories introduce additional difficulties. Robust detection therefore depends on representative training datasets, appropriate data augmentation, effective feature extraction, and systematic error analysis.

Custom object detection datasets should reflect the actual operational environment in which the trained model will be deployed. Data collection must capture representative object appearances, spatial distributions, environmental conditions, and challenging negative examples. Consistent annotation policies and carefully separated training, validation, and test datasets are necessary to ensure meaningful and reproducible performance evaluation.

In industrial computer vision, object detection supports product inspection, component identification, defect localization, automated sorting, and manufacturing process monitoring. Detected bounding boxes can define regions of interest for subsequent classification, segmentation, dimensional measurement, or regression models. This modular processing strategy enables complex inspection tasks to be divided into specialized and computationally manageable stages.

In robotics and Physical AI systems, object detection serves as an essential interface between visual perception and physical decision-making. Detected objects can provide inputs to tracking, depth estimation, obstacle avoidance, navigation, and robotic manipulation. However, two-dimensional bounding boxes alone do not establish three-dimensional positions, physical dimensions, or reliable object identities across successive video frames.

Real-time detection introduces additional engineering requirements beyond predictive accuracy. Inference latency, processing throughput, memory consumption, energy efficiency, and hardware compatibility influence the practical suitability of a detection architecture. Edge AI systems must carefully balance input resolution, model complexity, and computational resources while maintaining sufficient detection reliability under continuous operating conditions.

Object detection ultimately represents a transition from image-level recognition toward structured spatial understanding. The integration of convolutional feature extraction, multi-scale representation, classification, localization, and prediction refinement enables AI systems to interpret individual entities within complex environments. These principles establish the foundation for advanced detection architectures, instance segmentation, object tracking, and autonomous perception systems.

객체 탐지(Object Detection)는 이미지 또는 비디오 프레임 내에 존재하는 개별 객체를 식별하고 위치를 파악하는 것을 목표로 하는 핵심 컴퓨터 비전(Computer Vision) 작업이다. 이미지 분류(Image Classification)가 전체 이미지에 의미론적 레이블(Semantic Label)을 부여하는 것과 달리, 객체 탐지는 어떤 객체가 존재하는지뿐만 아니라 해당 객체가 이미지의 어느 위치에 있는지도 결정한다. 이러한 기능을 통해 인공지능 시스템은 복잡한 시각적 환경을 구조화된 표현으로 변환할 수 있다.

객체 탐지의 주요 목표는 비정형 시각 정보를 의미 있는 객체 단위 예측(Object-Level Prediction)의 집합으로 변환하는 것이다. 일반적으로 탐지된 각 객체는 클래스 레이블(Class Label), 바운딩 박스(Bounding Box), 신뢰도 점수(Confidence Score)로 표현된다. 이 세 가지 구성 요소는 각각 객체의 의미적 정체성, 공간적 위치, 예측의 신뢰성을 설명하며, 후속 처리 시스템이 시각적 관측 결과를 해석할 수 있도록 한다.

이미지 분류는 일반적으로 사전에 정의된 범주에 대응하는 고정 차원의 출력(Fixed-Dimensional Output)을 생성한다. 그러나 객체 탐지는 서로 다른 위치, 크기, 외형을 가진 가변적인 수의 객체를 처리해야 한다. 하나의 이미지에는 관련 객체가 전혀 없을 수도 있고, 하나만 존재할 수도 있으며, 서로 겹치는 수백 개의 객체가 포함될 수도 있다. 이러한 가변성은 객체 탐지를 기존 분류보다 복잡한 구조적 예측 문제(Structured Prediction Problem)로 만든다.

바운딩 박스는 객체 탐지에서 가장 널리 사용되는 공간적 표현 방식이다. 직사각형 형태의 바운딩 박스는 좌측 상단과 우측 하단의 좌표 또는 중심 위치, 너비, 높이를 사용하여 정의할 수 있다. 바운딩 박스는 객체 위치를 계산 효율적으로 근사하는 방법을 제공하지만, 반드시 객체의 정확한 경계나 불규칙한 기하학적 형태까지 표현하는 것은 아니다.

객체 탐지는 통합된 학습 프레임워크(Unified Learning Framework) 안에서 분류와 위치 추정을 결합한다. 분류(Classification)는 객체와 관련된 의미적 범주를 결정하고, 위치 추정(Localization)은 객체의 공간 좌표를 예측한다. 두 작업은 밀접하게 연관되어 있다. 정확한 객체 인식은 관련 공간 영역을 식별하는 데 의존하며, 신뢰할 수 있는 위치 추정은 객체의 특징과 주변 배경 정보를 구분하는 능력을 필요로 한다.

합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 관계를 유지하면서 계층적인 시각적 표현(Hierarchical Visual Representation)을 학습하기 때문에 객체 탐지를 위한 효과적인 기반을 제공한다. 초기 합성곱 계층(Convolutional Layer)은 에지(Edge), 기울기(Gradient), 텍스처(Texture)와 같은 저수준 특징을 추출한다. 더 깊은 계층은 객체의 구성 요소, 기하학적 패턴, 의미적 구조를 점진적으로 포착하여 더욱 복잡한 시각적 객체를 인식할 수 있도록 지원한다.

공간 정보를 전역 평균 풀링(Global Average Pooling) 등을 통해 압축하는 기존 이미지 분류 네트워크와 달리, 객체 탐지 네트워크는 충분한 공간 해상도(Spatial Resolution)를 유지해야 한다. 과도한 다운샘플링(Downsampling)은 특히 작은 객체에서 중요한 위치 정보를 제거할 수 있다. 따라서 객체 탐지 아키텍처는 CNN의 여러 단계에서 추출한 특징 맵(Feature Map)을 활용하여 의미적 추상화와 공간적 정밀도 사이의 균형을 유지한다.

일반적인 최신 CNN 기반 객체 탐지 아키텍처는 백본(Backbone), 넥(Neck), 헤드(Head)로 구성된다. 백본은 입력 이미지에서 계층적인 시각적 특징을 추출한다. 넥은 서로 다른 공간 해상도의 특징을 통합하며, 탐지 헤드(Detection Head)는 객체 분류와 위치 추정 결과를 생성한다. 이러한 모듈형 구성은 유연한 아키텍처 설계와 체계적인 성능 최적화를 지원한다.

객체가 동일한 이미지 안에서도 상당히 다른 크기로 나타날 수 있기 때문에 다중 스케일 특징 표현(Multi-Scale Feature Representation)은 특히 중요하다. 멀리 있는 보행자는 몇 개의 픽셀만 차지할 수 있지만, 가까이 있는 차량은 이미지의 상당 부분을 차지할 수 있다. 특징 피라미드 구조(Feature Pyramid Structure)는 고해상도 공간 정보와 깊은 합성곱 계층에서 얻은 풍부한 의미적 표현을 결합하여 이러한 문제를 해결한다.

역사적으로 객체 탐지 시스템은 슬라이딩 윈도우(Sliding Window), 수작업 설계 특징(Handcrafted Features), 기존 머신러닝 분류기에 의존했다. 후보 이미지 영역은 하르 유사 특징(Haar-like Features)이나 방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG)과 같은 표현을 사용하여 평가되었다. 이러한 방법은 제한된 환경에서 실용적인 성과를 거두었지만, 수작업으로 설계된 특징에 대한 의존성으로 인해 다양하고 복잡한 시각적 조건에 적응하는 데 한계가 있었다.

영역 기반 합성곱 신경망(Region-based Convolutional Neural Network)의 도입은 수작업 특징 표현을 학습된 시각적 특징으로 대체함으로써 객체 탐지 성능을 크게 향상시켰다. R-CNN은 후보 객체 영역에 합성곱 신경망을 적용했으며, Fast R-CNN은 특징 추출을 공유함으로써 계산 효율성을 개선했다. 이후 Faster R-CNN은 학습된 특징을 기반으로 후보 영역을 직접 생성하는 영역 제안 네트워크(Region Proposal Network, RPN)를 도입했다.

2단계 객체 탐지기(Two-Stage Detector)는 일반적으로 후보 영역 생성과 최종 분류 및 바운딩 박스 보정을 분리한다. 첫 번째 단계에서는 객체가 포함되어 있을 가능성이 있는 영역을 식별하고, 두 번째 단계에서는 해당 후보 영역을 평가하고 보정한다. 이러한 분리 방식은 정확한 위치 추정과 객체 인식을 지원할 수 있지만, 추가적인 처리 단계로 인해 추론 지연 시간(Inference Latency)과 계산 복잡도가 증가할 수 있다.

1단계 객체 탐지기(One-Stage Detector)는 별도의 영역 제안 단계를 거치지 않고 이미지 특징으로부터 객체 범주와 바운딩 박스 좌표를 직접 예측한다. 단일 단계 멀티박스 검출기(Single Shot MultiBox Detector, SSD), RetinaNet, YOLO 계열 아키텍처는 이러한 접근 방식의 중요한 발전 사례이다. 통합된 예측 구조를 통해 효율적인 추론과 실시간 시각적 인식이 필요한 응용 분야에 특히 적합하다.

앵커 기반 탐지 방식(Anchor-Based Detection)은 서로 다른 크기와 종횡비(Aspect Ratio)를 가진 사전 정의된 기준 박스(Reference Box)를 사용하여 바운딩 박스 예측을 유도한다. 학습 과정에서 이러한 기준 박스는 공간적 매칭 기준에 따라 정답 객체와 연결된다. 네트워크는 앵커를 기준으로 분류 결과와 좌표 보정값을 학습하며, 이를 통해 다양한 기하학적 특성을 가진 객체를 탐지할 수 있다.

앵커 프리 탐지 방식(Anchor-Free Detection)은 사전에 정의된 바운딩 박스 템플릿에 대한 의존성을 줄이고, 객체 중심점(Object Center), 경계까지의 거리 또는 기타 공간적 표현을 직접 예측한다. 이러한 접근 방식은 아키텍처 설정을 단순화하고 수동으로 선택한 앵커 파라미터에 대한 민감도를 낮출 수 있다. 그러나 앵커 사용 여부와 관계없이 학습 목표의 효과적인 할당과 정확한 위치 추정은 여전히 중요하다.

객체 탐지 학습(Object Detection Training)에는 일반적으로 객체 범주와 해당 바운딩 박스 좌표가 주석으로 표시된 이미지가 필요하다. 학습 과정에서 예측된 객체 후보는 타깃 할당 메커니즘(Target Assignment Mechanism)을 통해 정답 객체와 연결된다. 이러한 주석의 품질과 일관성은 모델이 신뢰할 수 있는 의미적 표현과 정확한 공간적 위치 추정을 학습하는 능력에 직접적인 영향을 미친다.

학습 목적 함수(Training Objective)는 일반적으로 분류 손실(Classification Loss)과 바운딩 박스 회귀 손실(Bounding Box Regression Loss)을 결합하며, 일부 아키텍처는 객체성 손실(Objectness Loss)이나 위치 품질 손실(Localization Quality Loss)을 추가로 포함한다. 분류 손실은 잘못된 범주 예측에 불이익을 부여하고, 회귀 손실은 예측된 바운딩 박스와 정답 바운딩 박스 사이의 차이를 측정한다. 이러한 목적 함수의 균형을 조정하는 것은 의미적 정확도와 공간적 정밀도를 함께 향상시키는 데 필수적이다.

전경과 배경의 불균형(Foreground-Background Imbalance)은 객체 탐지에서 중요한 과제이다. 이미지 내 대부분의 후보 위치는 의미 있는 객체가 아닌 배경 영역에 해당한다. 적절한 학습 전략이 없다면 이러한 다수의 음성 예제(Negative Example)가 최적화 과정을 지배할 수 있다. 포컬 로스(Focal Loss), 균형 샘플링(Balanced Sampling), 적응형 타깃 할당(Adaptive Target Assignment)과 같은 기법은 정보량이 높은 예제와 탐지하기 어려운 객체 인스턴스에 더 많은 학습 비중을 부여하는 데 도움을 준다.

추론 과정(Inference)에서 기존 탐지 네트워크는 동일한 객체에 대해 서로 겹치는 여러 예측 결과를 생성할 수 있다. 비최대 억제(Non-Maximum Suppression, NMS)는 신뢰도 점수를 비교하고 공간적 중첩 정도를 계산하여 중복 바운딩 박스를 제거하는 데 일반적으로 사용된다. 적절한 억제 임계값(Suppression Threshold)을 설정하는 것이 중요하다. 과도한 억제는 서로 인접한 객체를 제거할 수 있으며, 억제가 부족하면 중복 탐지와 부정확한 객체 수 계산이 발생할 수 있다.

트랜스포머 기반 객체 탐지 아키텍처(Transformer-Based Detection Architecture)는 객체 탐지 문제를 해결하기 위한 대안적인 접근 방식을 제시한다. DETR(Detection Transformer)은 이미지 특징 추출에 어텐션 메커니즘(Attention Mechanism)과 집합 기반 예측(Set-Based Prediction)을 결합한다. 이 방식의 매칭 목적 함수는 각 객체에 대해 고유한 예측이 생성되도록 유도하며, 원래의 DETR 아키텍처에서는 기존의 비최대 억제 과정이 필요하지 않다. 다만 일부 DETR 변형 모델은 CNN 기반 특징 백본을 계속 사용한다.

객체 탐지 평가는 분류의 정확성과 위치 추정의 정확성을 모두 고려하는 지표를 필요로 한다. IoU(Intersection over Union)는 예측된 바운딩 박스와 정답 바운딩 박스가 겹치는 영역을 두 박스의 합집합 영역으로 나누어 측정한다. 일반적으로 예측된 객체의 범주가 정답과 일치하고 공간적 중첩 정도가 지정된 임계값을 충족하면 올바른 탐지로 간주한다.

정밀도(Precision)와 재현율(Recall)은 객체 탐지 성능의 상호 보완적인 측면을 설명한다. 정밀도는 보고된 탐지 결과 중 실제 객체에 해당하는 비율을 측정하며, 재현율은 정답 객체 중 성공적으로 탐지된 비율을 측정한다. 신뢰도 임계값(Confidence Threshold)을 조정하면 이 두 지표 사이의 균형이 달라지므로, 실제 객체 탐지 시스템에서는 임계값 선택이 중요한 고려 사항이 된다.

평균 정밀도(Average Precision, AP)는 특정 객체 범주에 대한 정밀도-재현율 관계(Precision-Recall Relationship)를 종합하여 탐지 성능을 나타낸다. 평균 평균 정밀도(Mean Average Precision, mAP)는 여러 객체 범주의 AP 값을 집계하며, 일부 벤치마크에서는 여러 IoU 임계값에 대한 결과까지 포함한다. 이러한 지표는 객체 탐지 아키텍처를 비교하고 위치 추정 품질을 평가하기 위한 표준화된 기반을 제공한다.

실제 환경에서 객체 탐지는 조명 변화, 모션 블러(Motion Blur), 가림(Occlusion), 배경 복잡성, 카메라 시점의 차이 등 환경적 변동에 대응해야 한다. 작은 객체, 밀집된 객체 인스턴스, 시각적으로 유사한 범주는 추가적인 어려움을 발생시킨다. 따라서 강건한 객체 탐지(Robust Object Detection)는 대표성 있는 학습 데이터셋, 적절한 데이터 증강(Data Augmentation), 효과적인 특징 추출, 체계적인 오류 분석(Error Analysis)에 의존한다.

사용자 정의 객체 탐지 데이터셋(Custom Object Detection Dataset)은 학습된 모델이 실제로 배포될 운영 환경을 반영해야 한다. 데이터 수집 과정에서는 대표적인 객체 외형, 공간적 분포, 환경 조건, 탐지가 어려운 배경 사례를 포함해야 한다. 일관된 주석 정책과 신중하게 분리된 학습, 검증, 테스트 데이터셋은 의미 있고 재현 가능한 성능 평가를 보장하는 데 필요하다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 객체 탐지는 제품 검사, 부품 식별, 결함 위치 파악, 자동 분류, 제조 공정 모니터링 등을 지원한다. 탐지된 바운딩 박스는 후속 분류, 세그멘테이션(Segmentation), 치수 측정(Dimensional Measurement), 회귀 모델(Regression Model)을 위한 관심 영역(Region of Interest, ROI)을 정의할 수 있다. 이러한 모듈형 처리 전략은 복잡한 검사 작업을 전문화되고 계산 효율적인 여러 단계로 분리할 수 있도록 한다.

로보틱스(Robotics)와 피지컬 AI(Physical AI) 시스템에서 객체 탐지는 시각적 인식과 물리적 의사결정 사이를 연결하는 핵심 인터페이스 역할을 한다. 탐지된 객체 정보는 추적(Tracking), 깊이 추정(Depth Estimation), 장애물 회피(Obstacle Avoidance), 내비게이션(Navigation), 로봇 조작(Robotic Manipulation)의 입력으로 활용될 수 있다. 그러나 2차원 바운딩 박스만으로는 3차원 위치, 물리적 치수 또는 연속적인 비디오 프레임에 걸친 신뢰할 수 있는 객체 정체성을 확정할 수 없다.

실시간 객체 탐지(Real-Time Object Detection)는 예측 정확도 외에도 추가적인 엔지니어링 요구 사항을 수반한다. 추론 지연 시간, 처리량(Throughput), 메모리 사용량, 에너지 효율성, 하드웨어 호환성은 탐지 아키텍처의 실제 적용 가능성에 영향을 미친다. 엣지 AI(Edge AI) 시스템은 지속적인 운영 환경에서 충분한 탐지 신뢰성을 유지하면서 입력 해상도, 모델 복잡도, 계산 자원 사이의 균형을 신중하게 조정해야 한다.

궁극적으로 객체 탐지는 이미지 수준의 인식(Image-Level Recognition)에서 구조화된 공간 이해(Structured Spatial Understanding)로 나아가는 전환을 의미한다. 합성곱 특징 추출, 다중 스케일 표현, 분류, 위치 추정, 예측 보정의 통합을 통해 AI 시스템은 복잡한 환경에 존재하는 개별 객체를 해석할 수 있다. 이러한 원리는 고급 객체 탐지 아키텍처, 인스턴스 세그멘테이션(Instance Segmentation), 객체 추적(Object Tracking), 자율 인식 시스템(Autonomous Perception System)을 이해하고 구현하기 위한 기반을 제공한다.

## 10.01 Backbone Neck Head Structure

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

A modern convolutional neural network-based object detection system is commonly organized into three major architectural components: the backbone, the neck, and the detection head. Each component performs a distinct but complementary function within the detection pipeline. The backbone extracts visual representations from the input image, the neck combines information across different feature levels, and the head converts the resulting representations into object classification and localization predictions. This modular architecture provides a flexible foundation for designing accurate and computationally efficient object detectors.

The backbone is responsible for transforming raw image pixels into hierarchical feature representations that contain increasingly meaningful visual information. It typically consists of convolutional layers, normalization operations, activation functions, and downsampling blocks. Early layers capture relatively simple patterns such as edges, corners, colors, and textures, while deeper layers identify more complex structures, including object parts and category-specific semantic patterns. The backbone therefore provides the fundamental visual understanding required by subsequent detection components.

Most CNN-based detection systems use established image classification architectures as their backbone networks. Common examples include ResNet, ResNeXt, CSPDarknet, EfficientNet, MobileNet, and ConvNeXt. These architectures have different characteristics in terms of computational complexity, feature extraction capability, memory consumption, and inference speed. Selecting an appropriate backbone depends on the target application, available hardware, image resolution, object characteristics, and required detection accuracy.

A backbone generally produces feature maps at several intermediate stages rather than generating only one final representation. As the network becomes deeper, spatial dimensions decrease while the number of feature channels generally increases. For example, an input image may produce feature maps at progressively reduced resolutions corresponding to strides of 4, 8, 16, and 32 pixels. These representations contain complementary information that can be exploited by the neck to support object detection across different scales.

The spatial resolution of backbone feature maps has a direct influence on localization performance. High-resolution feature maps preserve detailed spatial structures and are particularly useful for detecting small objects. Lower-resolution feature maps contain more abstract semantic information and are generally effective for recognizing large objects or visually complex categories. A detection architecture must therefore preserve and extract useful information from multiple backbone stages instead of relying exclusively on the deepest feature representation.

Downsampling is an essential operation within most backbone architectures because it reduces computational requirements and expands the effective receptive field. Strided convolutions and pooling operations are commonly used to progressively reduce spatial dimensions. However, excessive downsampling can remove fine-grained information that is important for detecting small or closely positioned objects. Backbone design must balance computational efficiency with the preservation of spatial details required for accurate localization.

The receptive field determines how much of the original input image contributes to a particular feature activation. Early backbone layers have relatively small receptive fields and respond to local visual patterns, whereas deeper layers integrate information from increasingly large image regions. This hierarchical expansion allows the network to understand both local appearance and broader contextual relationships. Effective object detection requires an appropriate combination of local details and global context.

The neck connects the backbone and detection head by transforming and integrating feature maps from multiple backbone stages. Its primary purpose is to improve multi-scale feature representation so that the detection head can recognize objects with different sizes and visual characteristics. Without an effective neck, a detector may depend too heavily on a particular feature resolution, resulting in poor performance when objects appear at significantly different scales within the same image.

Feature Pyramid Network, commonly known as FPN, is one of the most influential neck architectures used in CNN-based object detection. FPN combines high-level semantic features with lower-level spatially detailed features through a top-down pathway and lateral connections. The top-down pathway progressively increases feature resolution, while lateral connections integrate corresponding backbone representations. This process produces a pyramid of feature maps containing both semantic information and spatial detail.

The fundamental principle of FPN is that different backbone stages contain complementary information. Deep feature maps provide strong semantic representations but have limited spatial resolution. Shallow feature maps preserve detailed object boundaries and positional information but contain less abstract semantic information. By combining these representations, FPN creates feature maps that are more suitable for detecting objects across different spatial scales than those obtained from individual backbone stages.

Feature integration commonly involves convolutional transformations, channel alignment, spatial resizing, and element-wise addition or concatenation. Before combining feature maps, their channel dimensions and spatial resolutions must be made compatible. Convolutional layers can project features into a common channel dimension, while upsampling and downsampling operations adjust their spatial dimensions. These transformations enable information from different network stages to be integrated into a consistent multi-scale representation.

Path Aggregation Network, or PANet, extends the conventional feature pyramid concept by introducing an additional bottom-up information pathway. While FPN primarily transfers semantic information from deeper layers toward higher-resolution representations, PANet also propagates localization information from lower-level features toward deeper representations. This bidirectional feature aggregation strengthens information exchange across different resolutions and can improve object localization and recognition.

Other neck architectures introduce different strategies for balancing feature quality and computational efficiency. Path Aggregation Feature Pyramid Network, BiFPN, and various cross-stage feature aggregation structures provide alternative approaches to multi-scale integration. BiFPN, for example, uses weighted feature fusion to learn the relative importance of different input representations. Such architectures allow the network to emphasize useful feature sources while controlling unnecessary computational overhead.

The neck can also influence the overall computational cost of a detection model. Increasing the number of feature fusion stages or channel dimensions may improve representation quality, but it also increases memory requirements and processing time. Efficient neck architectures therefore seek to preserve useful multi-scale information while minimizing redundant operations. This consideration is particularly important for real-time applications and edge deployment environments with limited computing resources.

The detection head is responsible for converting the feature representations received from the neck into final object predictions. It typically contains convolutional layers that process each feature level and generate outputs associated with object categories, bounding box coordinates, and confidence estimates. The head determines how the learned visual representations are translated into structured detection results. Its design therefore directly affects classification accuracy, localization precision, prediction density, and inference efficiency.

A conventional detection head performs two major prediction tasks: classification and bounding box regression. Classification estimates the probability that a candidate location contains an object belonging to a particular category. Bounding box regression estimates the geometric parameters required to represent the object\'s location and dimensions. Some architectures also include an objectness branch that estimates whether a candidate prediction corresponds to an actual object rather than background.

In anchor-based detection architectures, the detection head generates predictions relative to predefined anchor boxes. Each spatial location may be associated with multiple anchors having different scales and aspect ratios. The network predicts category scores and coordinate adjustments for these anchors. This approach provides a structured mechanism for representing objects with different geometric characteristics, although it introduces additional design decisions involving anchor configuration, matching strategies, and the number of candidate predictions.

Anchor-free detection heads adopt a different prediction strategy by directly estimating object centers, boundary distances, or other geometric representations. Rather than relying on predefined reference boxes, they learn to identify object-related spatial positions from feature maps. This design can simplify detector configuration and reduce the number of anchor-related hyperparameters. However, effective target assignment and appropriate treatment of overlapping objects remain important considerations during training.

Many modern detection architectures use separate classification and regression branches within the detection head. The classification branch focuses on distinguishing object categories, while the regression branch concentrates on predicting accurate bounding box coordinates. Separating these tasks can reduce interference between their learning objectives because semantic classification and geometric localization do not always require identical feature representations. Some architectures use shared convolutional layers before dividing the prediction pathways, providing a balance between parameter efficiency and task specialization.

The detection head may operate on several feature pyramid levels simultaneously. Each level is responsible for processing objects within a particular range of spatial scales, although the exact assignment strategy depends on the architecture and training procedure. High-resolution feature levels generally provide predictions for small objects, while lower-resolution levels are more suitable for larger objects. Combining these predictions allows the detector to handle substantial variation in object size without processing the entire image at a single resolution.

The relationship between backbone, neck, and head is not simply a sequential transfer of independent outputs. Their operations are closely connected through end-to-end optimization. During training, detection losses generated by the head propagate backward through the neck and into the backbone. Consequently, the backbone learns representations that are useful for detection rather than only reproducing the feature distributions required by an image classification task. The neck and head therefore influence how the backbone develops its internal visual representations.

The loss functions used by the detection head generally include classification loss and bounding box regression loss. Depending on the architecture, objectness loss, centerness loss, distribution-based localization loss, or other auxiliary objectives may also be included. These losses measure different aspects of prediction quality and contribute to the overall optimization objective. Appropriate weighting is important because classification and localization can have different numerical scales and learning characteristics.

The complete architecture must also support efficient feature propagation and gradient optimization. Residual connections, cross-stage partial connections, normalization layers, and carefully designed convolutional blocks can improve information flow throughout the network. These techniques are particularly useful in deeper detection architectures where optimization difficulty and computational overhead can become significant. Architectural efficiency should therefore be considered across all three components rather than evaluated only through backbone complexity.

The backbone, neck, and head can be independently modified to some extent, making the overall detection architecture highly modular. A lightweight backbone can be combined with an efficient feature pyramid and a compact detection head to produce an edge-oriented model. Conversely, a high-capacity backbone with a more sophisticated neck and detection head may be appropriate for applications requiring high accuracy and sufficient computational resources. This modularity supports systematic architecture exploration and application-specific optimization.

In practical object detection development, backbone selection should begin with the visual complexity and computational requirements of the target environment. Applications involving small industrial components may require high-resolution feature extraction and careful preservation of spatial information. Autonomous driving may require robust multi-scale perception across vehicles, pedestrians, road infrastructure, and distant objects. Robotic manipulation may prioritize accurate localization of relatively small objects and reliable feature extraction under changes in viewpoint and illumination.

The neck should be evaluated according to its ability to combine spatial and semantic information without introducing excessive latency. Feature pyramid structures are often effective when object sizes vary considerably, while lightweight aggregation strategies may be preferable when processing resources are limited. The detection head should then be selected according to the required prediction formulation, including anchor-based or anchor-free localization, category distribution, bounding box representation, and post-processing requirements.

The performance of the complete architecture cannot be determined by examining individual components in isolation. A powerful backbone may generate high-quality features, but an inefficient neck can fail to integrate them effectively. Similarly, a sophisticated neck cannot compensate completely for inadequate backbone representations or an unsuitable detection head. The final detection performance emerges from the interaction among feature extraction, feature aggregation, and prediction mechanisms.

Evaluation should therefore consider both model-level and system-level measurements. Detection metrics such as mean Average Precision, precision, recall, and Intersection over Union measure predictive quality. Engineering measurements such as parameter count, floating-point operations, memory consumption, inference latency, and throughput describe computational characteristics. Evaluating these measurements together provides a more complete understanding of whether a particular backbone-neck-head configuration is suitable for its intended application.

In real-world deployment, the three components must also be considered in relation to input resolution, batch size, hardware acceleration, numerical precision, and inference framework compatibility. A model that performs well during GPU-based training may behave differently when exported to ONNX or optimized through TensorRT. Changes in feature tensor dimensions, operator support, memory allocation, and execution scheduling can influence actual inference performance. Consequently, architectural evaluation should include deployment-oriented testing rather than relying exclusively on training results.

The backbone-neck-head structure provides a fundamental architectural framework for understanding modern CNN-based object detection. The backbone extracts hierarchical visual information, the neck combines complementary representations across multiple resolutions, and the head transforms these features into structured object predictions. Their coordinated operation enables accurate recognition and localization across complex visual environments. Understanding the responsibilities and interactions of these components establishes the foundation for studying two-stage detectors, one-stage detectors, YOLO architectures, multi-scale detection methods, and advanced object detection systems.

현대적인 합성곱 신경망 기반 객체 탐지 시스템(CNN-Based Object Detection System)은 일반적으로 백본(Backbone), 넥(Neck), 탐지 헤드(Detection Head)라는 세 가지 주요 아키텍처 구성 요소로 이루어진다. 각 구성 요소는 탐지 파이프라인(Detection Pipeline)에서 서로 구별되면서도 상호 보완적인 기능을 수행한다. 백본은 입력 이미지에서 시각적 표현을 추출하고, 넥은 서로 다른 특징 수준의 정보를 결합하며, 탐지 헤드는 최종적으로 객체 분류와 위치 추정 결과를 생성한다. 이러한 모듈형 아키텍처(Modular Architecture)는 정확하고 계산 효율적인 객체 탐지 모델을 설계하기 위한 유연한 기반을 제공한다.

백본(Backbone)은 원시 이미지 픽셀(Raw Image Pixel)을 계층적인 특징 표현(Hierarchical Feature Representation)으로 변환하는 역할을 담당한다. 일반적으로 합성곱 계층(Convolutional Layer), 정규화 연산(Normalization Operation), 활성화 함수(Activation Function), 다운샘플링 블록(Downsampling Block)으로 구성된다. 초기 계층은 에지(Edge), 모서리(Corner), 색상(Color), 텍스처(Texture)와 같은 비교적 단순한 패턴을 포착하며, 깊은 계층은 객체의 부분과 범주별 의미적 패턴(Category-Specific Semantic Pattern)을 포함한 더욱 복잡한 구조를 식별한다. 따라서 백본은 후속 탐지 구성 요소에 필요한 기본적인 시각적 이해를 제공한다.

대부분의 CNN 기반 객체 탐지 시스템은 이미지 분류 아키텍처를 기반으로 하는 기존 백본 네트워크를 사용한다. 대표적인 예로 ResNet, ResNeXt, CSPDarknet, EfficientNet, MobileNet, ConvNeXt 등이 있다. 이러한 아키텍처는 계산 복잡도, 특징 추출 능력, 메모리 사용량, 추론 속도 측면에서 서로 다른 특성을 가진다. 적절한 백본을 선택하려면 목표 응용 분야, 사용 가능한 하드웨어, 이미지 해상도, 객체의 특성, 요구되는 탐지 정확도를 함께 고려해야 한다.

백본은 일반적으로 하나의 최종 표현만 생성하는 것이 아니라 여러 중간 단계에서 특징 맵(Feature Map)을 출력한다. 네트워크가 깊어질수록 공간적 차원(Spatial Dimension)은 감소하고 특징 채널(Feature Channel)의 수는 일반적으로 증가한다. 예를 들어 입력 이미지로부터 스트라이드(Stride)가 각각 4, 8, 16, 32픽셀에 해당하는 점진적으로 축소된 해상도의 특징 맵을 생성할 수 있다. 이러한 표현들은 서로 보완적인 정보를 포함하며, 넥에서 활용되어 다양한 크기의 객체를 탐지하는 데 기여한다.

백본 특징 맵의 공간 해상도(Spatial Resolution)는 위치 추정 성능에 직접적인 영향을 미친다. 고해상도 특징 맵은 세밀한 공간 구조를 보존하므로 작은 객체를 탐지하는 데 특히 유용하다. 반면 저해상도 특징 맵은 더욱 추상화된 의미적 정보를 포함하며, 일반적으로 큰 객체나 시각적으로 복잡한 범주를 인식하는 데 효과적이다. 따라서 객체 탐지 아키텍처는 가장 깊은 특징 표현에만 의존하기보다는 여러 백본 단계에서 유용한 정보를 유지하고 추출해야 한다.

다운샘플링(Downsampling)은 계산 요구량을 줄이고 유효 수용 영역(Receptive Field)을 확장하기 때문에 대부분의 백본 아키텍처에서 필수적인 연산이다. 스트라이드 합성곱(Strided Convolution)과 풀링 연산(Pooling Operation)은 공간적 차원을 점진적으로 줄이는 데 일반적으로 사용된다. 그러나 과도한 다운샘플링은 작은 객체나 서로 가까이 위치한 객체를 탐지하는 데 중요한 세밀한 정보를 제거할 수 있다. 따라서 백본 설계에서는 계산 효율성과 정확한 위치 추정에 필요한 공간적 세부 정보의 보존 사이에서 균형을 유지해야 한다.

수용 영역(Receptive Field)은 특정 특징 활성화(Feature Activation)에 원본 입력 이미지의 어느 정도 범위가 영향을 미치는지를 결정한다. 백본의 초기 계층은 상대적으로 작은 수용 영역을 가지며 국소적인 시각 패턴에 반응한다. 반면 깊은 계층은 점점 더 넓은 이미지 영역의 정보를 통합한다. 이러한 계층적 확장을 통해 네트워크는 국소적인 외형과 더 넓은 문맥적 관계를 모두 이해할 수 있다. 효과적인 객체 탐지를 위해서는 국소적인 세부 정보와 전역적인 문맥 정보의 적절한 조합이 필요하다.

넥(Neck)은 백본과 탐지 헤드(Detection Head)를 연결하며, 여러 백본 단계에서 생성된 특징 맵을 변환하고 통합한다. 넥의 주요 목적은 다중 스케일 특징 표현(Multi-Scale Feature Representation)을 개선하여 탐지 헤드가 크기와 시각적 특성이 서로 다른 객체를 인식할 수 있도록 지원하는 것이다. 효과적인 넥이 없다면 탐지 모델은 특정 특징 해상도에 지나치게 의존할 수 있으며, 그 결과 동일한 이미지 안에서 객체 크기가 크게 달라지는 상황에서 탐지 성능이 저하될 수 있다.

특징 피라미드 네트워크(Feature Pyramid Network, FPN)는 CNN 기반 객체 탐지에서 사용되는 가장 영향력 있는 넥 아키텍처 중 하나이다. FPN은 하향식 경로(Top-Down Pathway)와 측면 연결(Lateral Connection)을 통해 고수준 의미적 특징과 저수준의 공간적으로 상세한 특징을 결합한다. 하향식 경로는 특징 해상도를 점진적으로 높이고, 측면 연결은 이에 대응하는 백본 표현을 통합한다. 이 과정을 통해 의미적 정보와 공간적 세부 정보를 모두 포함하는 특징 맵 피라미드를 생성한다.

FPN의 기본 원리는 백본의 서로 다른 단계가 상호 보완적인 정보를 포함한다는 것이다. 깊은 특징 맵은 강력한 의미적 표현을 제공하지만 공간 해상도가 제한적이다. 얕은 특징 맵은 객체의 경계와 위치 정보를 상세하게 보존하지만 추상화된 의미적 정보는 상대적으로 적다. 이러한 표현을 결합하면 개별 백본 단계에서 추출한 특징만 사용하는 경우보다 다양한 공간적 크기의 객체를 탐지하는 데 더욱 적합한 특징 맵을 생성할 수 있다.

특징 통합(Feature Integration)은 일반적으로 합성곱 변환(Convolutional Transformation), 채널 정렬(Channel Alignment), 공간 크기 조정(Spatial Resizing), 원소별 덧셈(Element-Wise Addition) 또는 연결(Concatenation)을 포함한다. 특징 맵을 결합하기 전에 채널 차원과 공간 해상도를 서로 호환되는 형태로 맞춰야 한다. 합성곱 계층은 특징을 공통 채널 차원으로 투영할 수 있으며, 업샘플링(Upsampling)과 다운샘플링 연산은 공간적 차원을 조정할 수 있다. 이러한 변환을 통해 서로 다른 네트워크 단계의 정보를 일관된 다중 스케일 표현으로 통합할 수 있다.

경로 집계 네트워크(Path Aggregation Network, PANet)는 추가적인 상향식 정보 경로(Bottom-Up Information Pathway)를 도입하여 기존 특징 피라미드 개념을 확장한다. FPN이 주로 깊은 계층의 의미적 정보를 고해상도 표현으로 전달하는 반면, PANet은 낮은 수준의 특징에서 얻은 위치 정보를 더 깊은 표현으로 전달한다. 이러한 양방향 특징 집계(Bidirectional Feature Aggregation)는 서로 다른 해상도 사이의 정보 교환을 강화하고 객체 위치 추정과 인식 성능을 향상시킬 수 있다.

다른 넥 아키텍처는 특징 품질과 계산 효율성 사이의 균형을 유지하기 위해 다양한 전략을 도입한다. 경로 집계 특징 피라미드 네트워크(Path Aggregation Feature Pyramid Network), BiFPN, 다양한 교차 단계 특징 집계 구조(Cross-Stage Feature Aggregation Structure)는 다중 스케일 통합을 위한 대안적인 접근 방식을 제공한다. 예를 들어 BiFPN은 가중치 기반 특징 융합(Weighted Feature Fusion)을 사용하여 서로 다른 입력 표현의 상대적인 중요도를 학습한다. 이러한 아키텍처를 통해 네트워크는 불필요한 계산 오버헤드를 제어하면서 유용한 특징 정보에 더 큰 비중을 부여할 수 있다.

넥은 탐지 모델 전체의 계산 비용에도 영향을 미친다. 특징 융합 단계나 채널 차원을 증가시키면 표현 품질을 향상시킬 수 있지만, 메모리 요구량과 처리 시간도 함께 증가한다. 따라서 효율적인 넥 아키텍처는 불필요한 연산을 최소화하면서 유용한 다중 스케일 정보를 보존하는 것을 목표로 한다. 이러한 고려 사항은 실시간 응용 분야와 계산 자원이 제한된 엣지 배포 환경(Edge Deployment Environment)에서 특히 중요하다.

탐지 헤드(Detection Head)는 넥에서 전달받은 특징 표현을 최종 객체 예측 결과로 변환하는 역할을 담당한다. 일반적으로 각 특징 수준을 처리하고 객체 범주, 바운딩 박스 좌표, 신뢰도 추정값과 관련된 출력을 생성하는 합성곱 계층을 포함한다. 탐지 헤드는 학습된 시각적 표현을 구조화된 탐지 결과로 변환하는 방식을 결정한다. 따라서 탐지 헤드의 설계는 분류 정확도, 위치 추정 정밀도, 예측 밀도, 추론 효율성에 직접적인 영향을 미친다.

일반적인 탐지 헤드는 분류(Classification)와 바운딩 박스 회귀(Bounding Box Regression)라는 두 가지 주요 예측 작업을 수행한다. 분류는 특정 후보 위치에 객체가 존재할 가능성과 해당 객체가 속하는 범주의 확률을 추정한다. 바운딩 박스 회귀는 객체의 위치와 크기를 표현하는 데 필요한 기하학적 파라미터를 예측한다. 일부 아키텍처는 실제 객체에 해당하는지 또는 배경에 해당하는지를 추정하는 객체성 분기(Objectness Branch)를 추가로 포함한다.

앵커 기반 객체 탐지 아키텍처(Anchor-Based Object Detection Architecture)에서 탐지 헤드는 사전에 정의된 앵커 박스(Anchor Box)를 기준으로 예측을 생성한다. 각 공간적 위치는 서로 다른 크기와 종횡비를 가진 여러 앵커와 연결될 수 있다. 네트워크는 이러한 앵커에 대한 범주 점수와 좌표 조정값을 예측한다. 이 접근 방식은 다양한 기하학적 특성을 가진 객체를 표현하기 위한 구조화된 메커니즘을 제공하지만, 앵커 설정, 매칭 전략, 후보 예측 수와 관련된 추가적인 설계 결정이 필요하다.

앵커 프리 탐지 헤드(Anchor-Free Detection Head)는 다른 예측 전략을 채택하여 객체 중심점(Object Center), 경계까지의 거리 또는 기타 기하학적 표현을 직접 추정한다. 사전에 정의된 기준 박스에 의존하는 대신 특징 맵으로부터 객체와 관련된 공간적 위치를 학습한다. 이러한 설계는 탐지기 구성을 단순화하고 앵커 관련 하이퍼파라미터를 줄일 수 있다. 그러나 학습 과정에서 효과적인 타깃 할당(Target Assignment)과 서로 겹치는 객체에 대한 적절한 처리는 여전히 중요한 고려 사항이다.

많은 최신 객체 탐지 아키텍처는 탐지 헤드 내부에 분리된 분류 분기(Classification Branch)와 회귀 분기(Regression Branch)를 사용한다. 분류 분기는 객체 범주를 구별하는 데 집중하고, 회귀 분기는 정확한 바운딩 박스 좌표를 예측하는 데 집중한다. 의미적 분류와 기하학적 위치 추정은 항상 동일한 특징 표현을 필요로 하는 것은 아니므로, 두 작업을 분리하면 학습 목표 사이의 간섭을 줄일 수 있다. 일부 아키텍처는 예측 경로를 분리하기 전에 합성곱 계층을 공유하여 파라미터 효율성과 작업별 전문화 사이의 균형을 유지한다.

탐지 헤드는 여러 특징 피라미드 수준에서 동시에 작동할 수 있다. 각 수준은 특정 범위의 공간적 크기를 가진 객체를 처리하지만, 정확한 할당 전략은 아키텍처와 학습 절차에 따라 달라진다. 일반적으로 고해상도 특징 수준은 작은 객체에 대한 예측을 제공하며, 저해상도 특징 수준은 큰 객체에 더 적합하다. 이러한 예측을 결합하면 단일 해상도에서 전체 이미지를 처리하는 방식보다 객체 크기의 상당한 변화에 효과적으로 대응할 수 있다.

백본, 넥, 헤드의 관계는 서로 독립적인 출력을 순차적으로 전달하는 단순한 구조가 아니다. 이들의 연산은 종단 간 최적화(End-to-End Optimization)를 통해 긴밀하게 연결된다. 학습 과정에서 탐지 헤드에서 생성된 손실(Detection Loss)은 역전파(Backpropagation)를 통해 넥과 백본으로 전달된다. 그 결과 백본은 이미지 분류 작업에 필요한 특징 분포를 재현하는 데만 집중하는 것이 아니라 객체 탐지에 유용한 표현을 학습한다. 따라서 넥과 헤드는 백본 내부의 시각적 표현이 발전하는 방식에도 영향을 미친다.

탐지 헤드에 사용되는 손실 함수(Loss Function)는 일반적으로 분류 손실(Classification Loss)과 바운딩 박스 회귀 손실(Bounding Box Regression Loss)을 포함한다. 아키텍처에 따라 객체성 손실(Objectness Loss), 중심성 손실(Centerness Loss), 분포 기반 위치 손실(Distribution-Based Localization Loss) 또는 기타 보조 목적 함수(Auxiliary Objective)가 추가될 수 있다. 이러한 손실은 예측 품질의 서로 다른 측면을 측정하고 전체 최적화 목표에 기여한다. 분류와 위치 추정은 수치적 규모와 학습 특성이 서로 다를 수 있으므로 적절한 가중치 설정이 중요하다.

전체 아키텍처는 효율적인 특징 전달과 기울기 최적화(Gradient Optimization)도 지원해야 한다. 잔차 연결(Residual Connection), 교차 단계 부분 연결(Cross-Stage Partial Connection), 정규화 계층(Normalization Layer), 신중하게 설계된 합성곱 블록(Convolutional Block)은 네트워크 전체의 정보 흐름을 개선할 수 있다. 이러한 기법은 최적화의 어려움과 계산 오버헤드가 커질 수 있는 깊은 탐지 아키텍처에서 특히 유용하다. 따라서 아키텍처 효율성은 백본의 복잡도만으로 평가하기보다는 세 가지 구성 요소 전체를 대상으로 고려해야 한다.

백본, 넥, 헤드는 어느 정도 독립적으로 수정할 수 있으므로 전체 객체 탐지 아키텍처는 높은 모듈성을 가진다. 경량 백본(Lightweight Backbone)은 효율적인 특징 피라미드와 소형 탐지 헤드(Compact Detection Head)와 결합하여 엣지 환경에 적합한 모델을 구성할 수 있다. 반대로 높은 용량의 백본(High-Capacity Backbone)에 더욱 정교한 넥과 탐지 헤드를 결합하면 높은 정확도와 충분한 계산 자원이 필요한 응용 분야에 적합할 수 있다. 이러한 모듈성은 체계적인 아키텍처 탐색과 응용 분야별 최적화를 지원한다.

실제 객체 탐지 시스템을 개발할 때 백본 선택은 대상 환경의 시각적 복잡성과 계산 요구 사항을 기준으로 시작해야 한다. 소형 산업 부품을 검사하는 응용 분야에서는 고해상도 특징 추출과 공간 정보의 세밀한 보존이 필요할 수 있다. 자율주행(Autonomous Driving)에서는 차량, 보행자, 도로 기반 시설, 원거리 객체를 대상으로 강건한 다중 스케일 인식이 요구된다. 로봇 조작(Robotic Manipulation)에서는 시점과 조명이 변화하는 환경에서도 상대적으로 작은 객체의 정확한 위치 추정과 신뢰할 수 있는 특징 추출이 중요할 수 있다.

넥은 과도한 지연 시간을 발생시키지 않으면서 공간 정보와 의미적 정보를 결합하는 능력을 기준으로 평가해야 한다. 객체 크기가 크게 달라지는 환경에서는 특징 피라미드 구조가 효과적인 경우가 많으며, 계산 자원이 제한된 환경에서는 경량 특징 집계 전략이 더 적합할 수 있다. 이후 탐지 헤드는 앵커 기반 또는 앵커 프리 위치 추정, 범주 분포, 바운딩 박스 표현 방식, 후처리 요구 사항 등을 고려하여 선택해야 한다.

전체 아키텍처의 성능은 개별 구성 요소를 독립적으로 살펴보는 것만으로 결정할 수 없다. 강력한 백본이 높은 품질의 특징을 생성하더라도 비효율적인 넥은 이러한 특징을 효과적으로 통합하지 못할 수 있다. 마찬가지로 정교한 넥도 불충분한 백본 표현이나 적절하지 않은 탐지 헤드의 한계를 완전히 보완할 수는 없다. 최종 탐지 성능은 특징 추출, 특징 집계, 예측 메커니즘 사이의 상호작용을 통해 결정된다.

따라서 평가는 모델 수준의 측정 지표와 시스템 수준의 측정 지표를 모두 고려해야 한다. 평균 평균 정밀도(Mean Average Precision, mAP), 정밀도(Precision), 재현율(Recall), 합집합 대비 교집합(Intersection over Union, IoU)과 같은 탐지 지표는 예측 품질을 측정한다. 파라미터 수(Parameter Count), 부동소수점 연산량(Floating-Point Operations), 메모리 사용량(Memory Consumption), 추론 지연 시간(Inference Latency), 처리량(Throughput)과 같은 엔지니어링 지표는 계산 특성을 설명한다. 이러한 지표를 함께 평가하면 특정 백본-넥-헤드 구성(Backbone-Neck-Head Configuration)이 목표 응용 분야에 적합한지 더욱 종합적으로 이해할 수 있다.

실제 배포 환경에서는 세 가지 구성 요소를 입력 해상도, 배치 크기(Batch Size), 하드웨어 가속(Hardware Acceleration), 수치 정밀도(Numerical Precision), 추론 프레임워크(Inference Framework) 호환성과 함께 고려해야 한다. GPU 기반 학습에서 우수한 성능을 보이는 모델이라도 ONNX로 내보내거나 TensorRT를 통해 최적화하면 동작 특성이 달라질 수 있다. 특징 텐서의 차원, 연산자 지원 여부, 메모리 할당, 실행 스케줄링의 변화는 실제 추론 성능에 영향을 미칠 수 있다. 따라서 아키텍처 평가는 학습 결과에만 의존하지 않고 배포 환경을 고려한 테스트를 포함해야 한다.

백본-넥-헤드 구조(Backbone-Neck-Head Structure)는 현대적인 CNN 기반 객체 탐지를 이해하기 위한 기본적인 아키텍처 프레임워크를 제공한다. 백본은 계층적인 시각 정보를 추출하고, 넥은 여러 해상도에 걸쳐 상호 보완적인 표현을 결합하며, 헤드는 이러한 특징을 구조화된 객체 예측 결과로 변환한다. 세 구성 요소의 협력적인 작동은 복잡한 시각 환경에서 정확한 객체 인식과 위치 추정을 가능하게 한다. 이러한 구성 요소의 역할과 상호작용을 이해하는 것은 2단계 탐지기(Two-Stage Detector), 1단계 탐지기(One-Stage Detector), YOLO 아키텍처, 다중 스케일 탐지 기법(Multi-Scale Detection Method), 고급 객체 탐지 시스템(Advanced Object Detection System)을 학습하기 위한 기반을 확립한다.

## 10.02 R CNN Fast R CNN Faster R CNN

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Region-based Convolutional Neural Networks represent a major milestone in the development of deep learning-based object detection. Before their introduction, many detection systems relied on handcrafted visual features, sliding-window strategies, and conventional machine learning classifiers. These approaches often required extensive manual feature engineering and struggled with complex object appearances. R-CNN introduced a new paradigm by combining region proposal methods with convolutional neural networks, enabling object detection systems to learn discriminative visual representations directly from image data.

The central idea behind region-based detection is to separate the problem of identifying potential object locations from the problem of recognizing the objects within those locations. Instead of evaluating every possible image window independently, a region proposal algorithm generates a smaller collection of candidate regions that are likely to contain objects. A CNN then extracts visual features from these regions, and classification and localization components determine their semantic categories and bounding box coordinates.

The original R-CNN architecture, introduced in 2014, demonstrated that convolutional neural networks could significantly improve object detection accuracy when combined with region proposals. Its processing pipeline consisted of region proposal generation, feature extraction, object classification, and bounding box refinement. This architecture established an important foundation for subsequent detection systems, although its computational requirements and multi-stage training procedure created substantial limitations for practical deployment.

R-CNN begins by receiving an input image and generating approximately two thousand candidate object regions using Selective Search. Selective Search combines image segmentation, color similarity, texture similarity, and region size information to identify possible object locations. The resulting proposals vary in position, scale, and aspect ratio. This approach reduces the search space compared with exhaustive sliding-window detection, but it introduces a separate preprocessing stage that is not learned jointly with the CNN.

Each candidate region is extracted from the original image and resized to a fixed spatial resolution before being passed through a convolutional neural network. This resizing operation allows the network to process regions with different original dimensions using a consistent input format. However, resizing may distort object proportions or remove useful spatial details. More importantly, the CNN performs a separate forward computation for every proposed region, resulting in substantial computational redundancy.

The CNN in the original R-CNN pipeline is commonly initialized using an image classification model pretrained on a large dataset such as ImageNet. Its final classification layer is replaced or adapted to produce feature representations suitable for object detection. The extracted feature vector is subsequently passed to class-specific Support Vector Machines, which determine whether the region belongs to a particular object category or represents background. This combination demonstrated the effectiveness of transferring learned visual features from classification to detection.

R-CNN also includes a bounding box regression component that refines the coordinates of candidate regions. The initial Selective Search proposals may not accurately align with the actual object boundaries. Bounding box regression learns coordinate adjustments that move these proposals closer to the ground-truth bounding boxes. By combining region classification and localization refinement, R-CNN improves the quality of object detection beyond simply assigning category labels to candidate regions.

Despite its significant accuracy improvements, the original R-CNN architecture has several computational disadvantages. Processing approximately two thousand candidate regions independently requires repeated CNN feature extraction. A single image therefore produces thousands of forward passes through the feature extraction network. This makes inference relatively slow and computationally expensive, limiting its suitability for real-time applications and large-scale deployment.

The training process of R-CNN is also relatively complex because it involves multiple independent stages. The CNN is first pretrained for image classification and then fine-tuned using region proposals. Separate Support Vector Machines are subsequently trained for object classification, followed by bounding box regression models. Because these components are optimized independently, the entire detection pipeline does not benefit from fully integrated end-to-end learning.

Fast R-CNN was introduced to address the computational inefficiencies of the original R-CNN architecture. Its central improvement was to process the entire input image through the CNN only once and then extract region-specific features from the resulting shared convolutional feature map. Instead of repeatedly applying the CNN to thousands of resized candidate regions, Fast R-CNN performs convolutional feature extraction at the image level and reuses these features for all region proposals.

The Fast R-CNN architecture begins with a complete input image that passes through a convolutional backbone. This produces a shared feature map representing the visual content of the entire image. Selective Search still generates candidate object regions, but these proposals are mapped onto the shared feature map rather than processed as independent image crops. This approach substantially reduces redundant computation and improves detection speed.

A key component of Fast R-CNN is the Region of Interest Pooling layer, commonly called RoI Pooling. Because candidate regions have different spatial dimensions, their corresponding feature map regions must be converted into a consistent representation before entering fully connected layers. RoI Pooling divides each region into a fixed number of spatial bins and applies a pooling operation within each bin. This produces fixed-size feature representations regardless of the original proposal dimensions.

RoI Pooling enables Fast R-CNN to share convolutional computation across all candidate regions while preserving region-specific information. Each pooled feature representation is passed through fully connected layers that produce two principal outputs. The first output contains classification scores for the object categories and background. The second output contains bounding box regression predictions that refine the candidate region coordinates. This unified prediction structure replaces the separate classification and regression training procedures used in the original R-CNN.

Fast R-CNN also introduces a multi-task loss function that jointly optimizes classification and bounding box regression. The classification component typically uses softmax cross-entropy, while the localization component uses a regression loss such as Smooth L1 Loss. Combining these objectives allows the network to learn object recognition and spatial refinement simultaneously. This joint optimization improves training efficiency and creates a more integrated detection framework.

Another important improvement in Fast R-CNN is its simplified training procedure. The backbone, RoI Pooling layer, classification branch, and bounding box regression branch can be trained together through backpropagation. Gradients from region-level predictions propagate through the shared feature map and into the convolutional backbone. This enables the entire learned feature extraction process to adapt directly to object detection requirements rather than being optimized only for image classification.

Fast R-CNN provides substantial improvements over the original R-CNN in both training and inference efficiency. Since convolutional operations are shared across candidate regions, the amount of repeated computation is significantly reduced. It also simplifies the training pipeline by replacing several independent optimization stages with a unified multi-task learning process. Nevertheless, Fast R-CNN still depends on Selective Search to generate region proposals, which remains a computational bottleneck.

Selective Search operates outside the neural network and does not benefit from gradient-based optimization. Its processing time can become significant, especially when the complete detection system must process large image collections or operate under strict latency constraints. Although Fast R-CNN accelerates feature extraction and region classification, its overall inference speed remains limited by the external proposal generation stage.

Faster R-CNN was introduced to address this remaining limitation by integrating region proposal generation directly into the neural network. Its most important contribution is the Region Proposal Network, commonly abbreviated as RPN. Rather than relying on Selective Search, Faster R-CNN uses a trainable convolutional network to generate candidate object regions from shared image features. This creates a more integrated architecture in which region proposal generation and object detection can share convolutional representations.

The Region Proposal Network operates on the convolutional feature map produced by the backbone. It applies a small sliding convolutional network across spatial locations and generates objectness scores and bounding box adjustments for predefined anchor boxes. Objectness scores estimate whether an anchor is likely to contain an object, while bounding box adjustments refine its position and dimensions. The resulting predictions are converted into candidate region proposals for subsequent processing.

Anchors provide predefined reference boxes with different scales and aspect ratios at each spatial location. This design allows the Region Proposal Network to identify objects with diverse geometric characteristics without requiring an independent proposal generator. During training, anchors are assigned positive or negative labels according to their overlap with ground-truth bounding boxes. Positive anchors correspond to likely object regions, while negative anchors represent background locations.

The Region Proposal Network applies bounding box regression to refine anchor coordinates and improve alignment with actual objects. Candidate proposals are then filtered according to their objectness scores. Non-Maximum Suppression is used to remove highly overlapping proposals, reducing redundant regions before they enter the detection stage. The remaining proposals are passed to RoI Pooling, which extracts fixed-size feature representations from the shared convolutional feature map.

The detection stage of Faster R-CNN follows the general structure introduced by Fast R-CNN. RoI Pooling produces region-specific features that are processed by fully connected layers. These layers generate object category predictions and further bounding box refinements. Consequently, Faster R-CNN performs proposal generation and final object detection through two connected stages that share the same underlying convolutional feature extraction network.

The integration of the Region Proposal Network and the detection network is one of the defining characteristics of Faster R-CNN. Both components use shared convolutional features, allowing the computational cost of image feature extraction to be distributed across proposal generation and object recognition. This shared representation significantly improves efficiency compared with systems that independently process candidate regions or rely on external proposal algorithms.

Training Faster R-CNN requires coordinated optimization of the Region Proposal Network and the final detection network. The original training strategy used an alternating optimization procedure in which the two components were trained in successive stages while sharing convolutional features. Later implementations introduced approximate joint training, allowing the combined network to be optimized more directly. The resulting framework supports coordinated learning of object proposal generation, classification, and localization.

Faster R-CNN commonly uses a multi-task objective that combines classification and localization losses from both the Region Proposal Network and the final detection head. The RPN classification loss evaluates whether anchors contain objects, while its regression loss measures bounding box coordinate accuracy. The detection head applies classification and regression losses to the selected proposals. Combining these objectives encourages both stages to improve their predictions throughout training.

The transition from R-CNN to Fast R-CNN and Faster R-CNN illustrates an important evolution in object detection architecture. R-CNN established region-based deep feature extraction but required repeated CNN computations for individual proposals. Fast R-CNN introduced shared image-level feature extraction and RoI Pooling, significantly reducing redundant computation. Faster R-CNN further integrated region proposal generation through a trainable Region Proposal Network, eliminating the dependency on Selective Search.

Although Faster R-CNN is substantially more efficient than its predecessors, it remains a two-stage detector. Its processing pipeline includes proposal generation followed by region-level classification and localization. These stages introduce additional computational operations compared with one-stage detectors that directly predict objects from feature maps. Nevertheless, the separation of proposal generation and final detection can provide strong localization performance and reliable recognition in complex visual environments.

The three architectures also demonstrate the importance of balancing computational efficiency and detection accuracy. R-CNN prioritizes region-level feature analysis but incurs considerable computational overhead. Fast R-CNN improves efficiency through shared feature extraction while retaining external region proposals. Faster R-CNN combines shared features with learned proposal generation, providing a more efficient and integrated two-stage detection framework.

In practical applications, Faster R-CNN is particularly useful when accurate object localization and reliable detection are more important than achieving the highest possible frame rate. Industrial inspection systems, medical image analysis, document understanding, and applications involving complex object arrangements can benefit from its region-based detection strategy. Its ability to process objects with varying sizes and overlapping spatial distributions makes it a valuable architecture for demanding visual recognition tasks.

Backbone selection remains an important factor in the performance of these region-based detectors. ResNet and ResNeXt are commonly used to extract hierarchical image features, while Feature Pyramid Networks can extend the architecture to support multi-scale detection. A stronger backbone may improve semantic representation, but it can also increase memory consumption and inference latency. Therefore, backbone capacity must be selected according to the target application and available computational resources.

The original Fast R-CNN architecture uses RoI Pooling to convert region features into fixed-size representations. However, quantizing region boundaries into discrete pooling bins can introduce spatial alignment errors. RoI Align was later introduced in Mask R-CNN to address this limitation by avoiding coarse coordinate quantization and using interpolation to extract more precisely aligned features. Although RoI Align is associated with a later architecture, it is important when understanding the subsequent evolution of region-based detection methods.

The development of R-CNN, Fast R-CNN, and Faster R-CNN established the architectural foundations of modern two-stage object detection. Their progression demonstrates how shared convolutional computation, trainable region proposals, and joint optimization can improve the efficiency and accuracy of visual recognition systems. Understanding these architectures provides essential knowledge for studying subsequent approaches such as Mask R-CNN, feature pyramid-based detectors, and modern one-stage object detection systems.

영역 기반 합성곱 신경망(Region-based Convolutional Neural Network)은 딥러닝 기반 객체 탐지(Deep Learning-Based Object Detection)의 발전 과정에서 중요한 이정표를 나타낸다. 이 기술이 등장하기 전까지 많은 객체 탐지 시스템은 수작업으로 설계한 시각적 특징(Handcrafted Visual Features), 슬라이딩 윈도우(Sliding Window) 전략, 기존 머신러닝 분류기에 의존했다. 이러한 접근 방식은 광범위한 수동 특징 엔지니어링(Manual Feature Engineering)을 요구했으며 복잡한 객체 외형을 처리하는 데 어려움이 있었다. R-CNN은 영역 제안(Region Proposal) 기법과 합성곱 신경망(CNN)을 결합하여 객체 탐지 시스템이 이미지 데이터로부터 판별력 있는 시각적 표현(Discriminative Visual Representation)을 직접 학습할 수 있도록 하는 새로운 패러다임을 제시했다.

영역 기반 탐지(Region-Based Detection)의 핵심 아이디어는 잠재적인 객체 위치를 식별하는 문제와 해당 영역에 존재하는 객체를 인식하는 문제를 분리하는 것이다. 가능한 모든 이미지 윈도우를 개별적으로 평가하는 대신, 영역 제안 알고리즘(Region Proposal Algorithm)이 객체를 포함할 가능성이 높은 소수의 후보 영역(Candidate Region)을 생성한다. 이후 CNN이 이러한 영역에서 시각적 특징을 추출하고, 분류 및 위치 추정 구성 요소가 객체의 의미적 범주와 바운딩 박스 좌표(Bounding Box Coordinates)를 결정한다.

2014년에 소개된 최초의 R-CNN 아키텍처는 영역 제안과 결합했을 때 합성곱 신경망이 객체 탐지 정확도를 크게 향상시킬 수 있음을 보여주었다. 이 아키텍처의 처리 파이프라인은 영역 제안 생성, 특징 추출, 객체 분류, 바운딩 박스 보정으로 구성되었다. 이러한 구조는 후속 객체 탐지 시스템을 위한 중요한 기반을 확립했지만, 높은 계산 요구량과 여러 단계로 구성된 학습 절차는 실제 배포에 상당한 제약을 만들었다.

R-CNN은 입력 이미지를 전달받은 후 선택적 탐색(Selective Search)을 사용하여 약 2,000개의 후보 객체 영역을 생성하는 것으로 시작한다. 선택적 탐색은 이미지 분할(Image Segmentation), 색상 유사도(Color Similarity), 텍스처 유사도(Texture Similarity), 영역 크기 정보를 결합하여 가능한 객체 위치를 식별한다. 생성된 후보 영역은 위치, 크기, 종횡비(Aspect Ratio)가 서로 다르다. 이러한 접근 방식은 모든 슬라이딩 윈도우를 검사하는 방식보다 탐색 공간을 줄여주지만, CNN과 공동으로 학습되지 않는 별도의 전처리 단계를 추가한다.

각 후보 영역은 원본 이미지에서 추출된 후 고정된 공간 해상도로 크기가 조정되어 합성곱 신경망에 입력된다. 이러한 크기 조정(Resizing) 작업을 통해 원래 크기가 서로 다른 영역도 일관된 입력 형식으로 처리할 수 있다. 그러나 크기 조정 과정에서 객체의 비율이 왜곡되거나 유용한 공간적 세부 정보가 손실될 수 있다. 더욱 중요한 문제는 CNN이 제안된 각 영역에 대해 별도의 순전파 연산(Forward Computation)을 수행한다는 점이다. 이로 인해 상당한 계산 중복이 발생한다.

최초의 R-CNN 파이프라인에서 사용하는 CNN은 일반적으로 ImageNet과 같은 대규모 데이터셋으로 사전 학습된 이미지 분류 모델을 초기화하여 활용한다. 이후 최종 분류 계층을 객체 탐지에 적합한 특징 표현을 생성하도록 교체하거나 조정한다. 추출된 특징 벡터(Feature Vector)는 다시 클래스별 서포트 벡터 머신(Support Vector Machine, SVM)에 전달되어 해당 영역이 특정 객체 범주에 속하는지 또는 배경에 해당하는지를 결정한다. 이러한 조합은 이미지 분류에서 학습한 시각적 특징을 객체 탐지로 전이하는 전이 학습(Transfer Learning)의 효과를 입증했다.

R-CNN은 후보 영역의 좌표를 보정하는 바운딩 박스 회귀(Bounding Box Regression) 구성 요소도 포함한다. 초기 선택적 탐색 제안 영역은 실제 객체의 경계와 정확하게 일치하지 않을 수 있다. 바운딩 박스 회귀는 이러한 제안 영역을 정답 바운딩 박스(Ground-Truth Bounding Box)에 더 가깝게 이동시키는 좌표 조정값을 학습한다. 영역 분류와 위치 보정을 결합함으로써 R-CNN은 후보 영역에 단순히 범주 레이블을 할당하는 것보다 높은 품질의 객체 탐지를 수행할 수 있다.

상당한 정확도 향상에도 불구하고 최초의 R-CNN 아키텍처는 여러 계산상의 단점을 가지고 있다. 약 2,000개의 후보 영역을 각각 독립적으로 처리하려면 CNN 특징 추출을 반복적으로 수행해야 한다. 따라서 하나의 이미지에 대해서도 특징 추출 네트워크를 통과하는 순전파 연산이 수천 번 발생할 수 있다. 이로 인해 추론 속도가 느리고 계산 비용이 높아져 실시간 응용 분야와 대규모 배포에 적합하지 않다는 한계가 있다.

R-CNN의 학습 과정 역시 여러 개의 독립적인 단계로 구성되어 비교적 복잡하다. 먼저 CNN을 이미지 분류 작업으로 사전 학습한 다음 영역 제안을 이용하여 미세 조정(Fine-Tuning)한다. 이후 객체 분류를 위한 별도의 서포트 벡터 머신을 학습하고, 마지막으로 바운딩 박스 회귀 모델을 학습한다. 이러한 구성 요소는 서로 독립적으로 최적화되기 때문에 전체 탐지 파이프라인이 완전히 통합된 종단 간 학습(End-to-End Learning)의 이점을 얻지 못한다.

Fast R-CNN은 최초의 R-CNN 아키텍처에서 발생하는 계산 비효율성을 해결하기 위해 도입되었다. 핵심적인 개선 사항은 전체 입력 이미지를 CNN으로 한 번만 처리한 다음, 공유 합성곱 특징 맵(Shared Convolutional Feature Map)에서 영역별 특징을 추출하는 것이다. 수천 개의 크기가 조정된 후보 영역에 CNN을 반복적으로 적용하는 대신, Fast R-CNN은 이미지 전체 수준에서 합성곱 특징을 추출하고 모든 영역 제안에 이 특징을 재사용한다.

Fast R-CNN 아키텍처는 전체 입력 이미지가 합성곱 백본(Convolutional Backbone)을 통과하는 것으로 시작한다. 이 과정에서 이미지 전체의 시각적 내용을 나타내는 공유 특징 맵이 생성된다. 선택적 탐색은 여전히 후보 객체 영역을 생성하지만, 이러한 제안 영역은 독립적인 이미지 크롭(Image Crop)으로 처리되지 않고 공유 특징 맵에 매핑된다. 이러한 접근 방식은 중복 계산을 크게 줄이고 탐지 속도를 향상시킨다.

Fast R-CNN의 핵심 구성 요소는 관심 영역 풀링 계층(Region of Interest Pooling Layer)이며, 일반적으로 RoI Pooling이라고 부른다. 후보 영역은 서로 다른 공간적 크기를 가지므로, 완전 연결 계층(Fully Connected Layer)에 입력하기 전에 해당 특징 맵 영역을 일관된 표현으로 변환해야 한다. RoI Pooling은 각 영역을 고정된 수의 공간적 구간(Spatial Bin)으로 나누고 각 구간에 풀링 연산을 적용한다. 이를 통해 원래 후보 영역의 크기와 관계없이 고정된 크기의 특징 표현을 생성할 수 있다.

RoI Pooling은 영역별 정보를 보존하면서 모든 후보 영역에 대해 합성곱 연산을 공유할 수 있도록 한다. 각각의 풀링된 특징 표현은 완전 연결 계층을 통과하여 두 가지 주요 출력을 생성한다. 첫 번째 출력은 객체 범주와 배경에 대한 분류 점수를 포함한다. 두 번째 출력은 후보 영역의 좌표를 보정하기 위한 바운딩 박스 회귀 예측값을 포함한다. 이러한 통합 예측 구조는 최초의 R-CNN에서 사용한 독립적인 분류 및 회귀 학습 절차를 대체한다.

Fast R-CNN은 분류와 바운딩 박스 회귀를 공동으로 최적화하는 다중 작업 손실 함수(Multi-Task Loss Function)도 도입했다. 분류 구성 요소는 일반적으로 소프트맥스 교차 엔트로피(Softmax Cross-Entropy)를 사용하며, 위치 추정 구성 요소는 Smooth L1 Loss와 같은 회귀 손실을 사용한다. 이러한 목적 함수를 결합하면 네트워크가 객체 인식과 공간적 보정을 동시에 학습할 수 있다. 이는 학습 효율성을 향상시키고 더욱 통합된 객체 탐지 프레임워크를 형성한다.

Fast R-CNN의 또 다른 중요한 개선 사항은 단순화된 학습 절차이다. 백본, RoI Pooling 계층, 분류 분기(Classification Branch), 바운딩 박스 회귀 분기(Regression Branch)를 역전파를 통해 함께 학습할 수 있다. 영역 수준 예측에서 발생한 기울기(Gradient)는 공유 특징 맵을 거쳐 합성곱 백본까지 전달된다. 이를 통해 전체 특징 추출 과정이 이미지 분류에만 최적화되는 것이 아니라 객체 탐지 요구 사항에 직접 적응할 수 있다.

Fast R-CNN은 최초의 R-CNN과 비교하여 학습 및 추론 효율성을 크게 향상시켰다. 합성곱 연산을 여러 후보 영역에서 공유하기 때문에 반복적인 계산량이 상당히 감소한다. 또한 여러 개의 독립적인 최적화 단계를 통합된 다중 작업 학습 과정으로 대체하여 학습 파이프라인을 단순화했다. 그러나 Fast R-CNN은 여전히 영역 제안을 생성하기 위해 선택적 탐색에 의존한다는 한계가 남아 있다.

선택적 탐색은 신경망 외부에서 실행되며 기울기 기반 최적화(Gradient-Based Optimization)의 이점을 얻지 못한다. 전체 탐지 시스템이 대규모 이미지 집합을 처리하거나 엄격한 지연 시간 제약 조건에서 작동해야 하는 경우 선택적 탐색의 처리 시간이 상당한 부담이 될 수 있다. Fast R-CNN은 특징 추출과 영역 분류를 가속하지만, 전체 추론 속도는 외부 후보 영역 생성 단계에 의해 여전히 제한된다.

Faster R-CNN은 이러한 한계를 해결하기 위해 영역 제안 생성을 신경망 내부에 직접 통합했다. 가장 중요한 기여는 영역 제안 네트워크(Region Proposal Network, RPN)이다. Faster R-CNN은 선택적 탐색에 의존하는 대신 학습 가능한 합성곱 신경망을 사용하여 공유 이미지 특징으로부터 후보 객체 영역을 생성한다. 이를 통해 영역 제안 생성과 객체 탐지가 특징 표현을 공유하는 더욱 통합된 아키텍처를 구성할 수 있다.

영역 제안 네트워크는 백본에서 생성된 합성곱 특징 맵을 기반으로 작동한다. 작은 슬라이딩 합성곱 네트워크(Sliding Convolutional Network)를 공간적 위치 전체에 적용하여 사전에 정의된 앵커 박스(Anchor Box)에 대한 객체성 점수(Objectness Score)와 바운딩 박스 조정값을 생성한다. 객체성 점수는 앵커가 객체를 포함할 가능성을 추정하며, 바운딩 박스 조정값은 앵커의 위치와 크기를 보정한다. 이렇게 생성된 예측값은 후속 처리 단계에서 사용할 후보 영역 제안으로 변환된다.

앵커(Anchor)는 각 공간적 위치에서 서로 다른 크기와 종횡비를 가진 사전 정의된 기준 박스를 제공한다. 이러한 설계를 통해 영역 제안 네트워크는 독립적인 영역 제안 생성기 없이도 다양한 기하학적 특성을 가진 객체를 식별할 수 있다. 학습 과정에서 앵커는 정답 바운딩 박스와의 중첩 정도에 따라 양성 또는 음성 레이블을 할당받는다. 양성 앵커(Positive Anchor)는 객체를 포함할 가능성이 높은 영역에 해당하며, 음성 앵커(Negative Anchor)는 배경 위치를 나타낸다.

영역 제안 네트워크는 바운딩 박스 회귀를 적용하여 앵커 좌표를 보정하고 실제 객체와의 정렬 정확도를 향상시킨다. 이후 후보 영역은 객체성 점수에 따라 필터링된다. 비최대 억제(Non-Maximum Suppression, NMS)는 중첩이 큰 후보 영역을 제거하여 탐지 단계로 전달되는 중복 영역을 줄이는 데 사용된다. 최종적으로 남은 제안 영역은 RoI Pooling으로 전달되어 공유 합성곱 특징 맵에서 고정된 크기의 특징 표현을 추출한다.

Faster R-CNN의 탐지 단계는 Fast R-CNN에서 도입한 기본 구조를 따른다. RoI Pooling은 영역별 특징을 생성하고, 이러한 특징은 완전 연결 계층을 통해 처리된다. 완전 연결 계층은 객체 범주 예측과 추가적인 바운딩 박스 보정 결과를 생성한다. 결과적으로 Faster R-CNN은 동일한 합성곱 특징 추출 네트워크를 공유하는 두 개의 연결된 단계를 통해 영역 제안 생성과 최종 객체 탐지를 수행한다.

영역 제안 네트워크와 탐지 네트워크의 통합은 Faster R-CNN을 정의하는 핵심적인 특징 중 하나이다. 두 구성 요소는 공유 합성곱 특징을 사용하므로 이미지 특징 추출에 필요한 계산 비용을 영역 제안 생성과 객체 인식에 분산할 수 있다. 이러한 공유 표현은 후보 영역을 독립적으로 처리하거나 외부 영역 제안 알고리즘에 의존하는 시스템과 비교하여 계산 효율성을 크게 향상시킨다.

Faster R-CNN의 학습에는 영역 제안 네트워크와 최종 탐지 네트워크의 협력적인 최적화가 필요하다. 초기 학습 전략에서는 두 구성 요소를 순차적인 단계로 학습하면서 합성곱 특징을 공유하는 교대 최적화(Alternating Optimization) 절차를 사용했다. 이후 구현에서는 근사 공동 학습(Approximate Joint Training)이 도입되어 결합된 네트워크를 더욱 직접적으로 최적화할 수 있게 되었다. 이러한 프레임워크는 객체 제안 생성, 분류, 위치 추정을 통합적으로 학습할 수 있도록 지원한다.

Faster R-CNN은 일반적으로 영역 제안 네트워크와 최종 탐지 헤드에서 발생하는 분류 손실과 위치 추정 손실을 결합한 다중 작업 목적 함수(Multi-Task Objective)를 사용한다. RPN 분류 손실은 앵커에 객체가 포함되어 있는지를 평가하며, 회귀 손실은 바운딩 박스 좌표의 정확도를 측정한다. 탐지 헤드는 선택된 제안 영역에 분류 손실과 회귀 손실을 적용한다. 이러한 목적 함수의 결합은 두 단계 모두 학습 과정에서 예측 성능을 향상시키도록 유도한다.

R-CNN에서 Fast R-CNN을 거쳐 Faster R-CNN으로 이어지는 과정은 객체 탐지 아키텍처의 중요한 발전을 보여준다. R-CNN은 영역 기반 딥러닝 특징 추출을 확립했지만 개별 제안 영역마다 CNN 연산을 반복해야 했다. Fast R-CNN은 공유 이미지 수준 특징 추출과 RoI Pooling을 도입하여 중복 계산을 크게 줄였다. Faster R-CNN은 학습 가능한 영역 제안 네트워크를 통해 후보 영역 생성을 더욱 통합함으로써 선택적 탐색에 대한 의존성을 제거했다.

Faster R-CNN은 이전 모델보다 훨씬 효율적이지만 여전히 2단계 탐지기(Two-Stage Detector)에 해당한다. 처리 파이프라인은 후보 영역 생성 이후 영역 수준의 분류와 위치 추정을 수행한다. 이러한 단계는 특징 맵에서 객체를 직접 예측하는 1단계 탐지기(One-Stage Detector)와 비교하여 추가적인 계산 연산을 발생시킨다. 그럼에도 후보 영역 생성과 최종 탐지를 분리하는 방식은 복잡한 시각 환경에서 강력한 위치 추정 성능과 신뢰할 수 있는 객체 인식을 제공할 수 있다.

세 가지 아키텍처는 계산 효율성과 탐지 정확도 사이의 균형을 유지하는 것이 중요하다는 점도 보여준다. R-CNN은 영역 수준 특징 분석을 우선시하지만 상당한 계산 오버헤드가 발생한다. Fast R-CNN은 외부 영역 제안을 유지하면서 특징 추출을 공유하여 효율성을 개선한다. Faster R-CNN은 공유 특징과 학습된 영역 제안 생성을 결합하여 더욱 효율적이고 통합된 2단계 탐지 프레임워크를 제공한다.

실제 응용 분야에서 Faster R-CNN은 가능한 가장 높은 프레임 속도보다 정확한 객체 위치 추정과 신뢰할 수 있는 탐지가 더 중요한 경우에 특히 유용하다. 산업 검사 시스템(Industrial Inspection System), 의료 영상 분석(Medical Image Analysis), 문서 이해(Document Understanding), 복잡한 객체 배열을 처리하는 응용 분야는 영역 기반 탐지 전략의 이점을 얻을 수 있다. 다양한 크기와 서로 중첩된 공간적 분포를 가진 객체를 처리할 수 있다는 점에서 까다로운 시각 인식 작업에 유용한 아키텍처이다.

백본 선택은 이러한 영역 기반 탐지기의 성능을 결정하는 중요한 요소로 남아 있다. ResNet과 ResNeXt는 계층적인 이미지 특징을 추출하기 위해 일반적으로 사용되며, 특징 피라미드 네트워크(Feature Pyramid Network, FPN)를 결합하면 다중 스케일 탐지(Multi-Scale Detection)를 지원하도록 아키텍처를 확장할 수 있다. 더욱 강력한 백본은 의미적 표현을 향상시킬 수 있지만 메모리 사용량과 추론 지연 시간도 증가시킬 수 있다. 따라서 백본의 용량은 목표 응용 분야와 사용 가능한 계산 자원에 따라 선택해야 한다.

최초의 Fast R-CNN 아키텍처는 RoI Pooling을 사용하여 영역 특징을 고정된 크기의 표현으로 변환한다. 그러나 영역 경계를 이산적인 풀링 구간으로 양자화(Quantization)하면 공간적 정렬 오류가 발생할 수 있다. 이후 Mask R-CNN에서 도입된 RoI Align은 거친 좌표 양자화를 피하고 보간법(Interpolation)을 사용하여 더욱 정확하게 정렬된 특징을 추출함으로써 이러한 한계를 해결했다. RoI Align은 후속 아키텍처와 관련된 기술이지만 영역 기반 탐지 방법의 발전 과정을 이해하는 데 중요하다.

R-CNN, Fast R-CNN, Faster R-CNN의 발전은 현대적인 2단계 객체 탐지의 아키텍처 기반을 확립했다. 이러한 발전 과정은 공유 합성곱 연산, 학습 가능한 영역 제안, 공동 최적화가 시각 인식 시스템의 효율성과 정확도를 어떻게 향상시킬 수 있는지를 보여준다. 이러한 아키텍처를 이해하는 것은 Mask R-CNN, 특징 피라미드 기반 탐지기(Feature Pyramid-Based Detector), 최신 1단계 객체 탐지 시스템(One-Stage Object Detection System)과 같은 후속 접근 방식을 학습하기 위한 필수적인 지식을 제공한다.

## 10.03 SSD and RetinaNet

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Single Shot MultiBox Detector and RetinaNet are important one-stage object detection architectures that address the need for accurate object localization with efficient inference. Unlike two-stage detectors such as Faster R-CNN, which first generate candidate object regions and then classify them, these architectures directly predict object categories and bounding box coordinates from convolutional feature maps. Their designs demonstrate how object detection can be performed through a unified prediction process without requiring a separate region proposal network.

The Single Shot MultiBox Detector, commonly known as SSD, was introduced to combine the detection accuracy of deep convolutional networks with the computational efficiency required for real-time applications. Its central principle is to perform object classification and localization in a single forward pass through the network. SSD eliminates the external region proposal stage and generates predictions directly from multiple feature maps at different spatial resolutions. This design makes it possible to detect objects of different sizes while maintaining relatively high inference speed.

SSD typically consists of a convolutional backbone followed by several additional convolutional layers that progressively reduce spatial resolution. The backbone extracts hierarchical visual features from the input image, while the additional layers generate feature maps suitable for object prediction. Common backbone choices include VGG-based architectures and other CNN designs that provide sufficient representational capacity. The complete network produces multiple feature maps, each responsible for detecting objects within different scale ranges.

A defining characteristic of SSD is its use of multiple feature maps for detection. Earlier feature maps have relatively high spatial resolution and preserve detailed information about object locations. These maps are particularly useful for detecting small objects. Deeper feature maps have lower spatial resolution but contain stronger semantic representations, making them more suitable for recognizing larger objects. By combining predictions from several feature levels, SSD can handle substantial variation in object size within a single image.

The multi-scale detection strategy is closely related to the hierarchical representation learned by convolutional neural networks. As an image passes through the backbone, spatial dimensions progressively decrease while semantic abstraction increases. SSD uses this hierarchy rather than relying exclusively on the deepest feature map. Each selected feature map contributes predictions to the final detection output, allowing the detector to combine local spatial details with higher-level semantic information.

SSD introduces predefined default boxes, which are commonly called anchor boxes, at each spatial location of its detection feature maps. These boxes have different scales and aspect ratios to represent objects with varying geometric characteristics. For each default box, the network predicts category confidence scores and coordinate offsets relative to the predefined reference box. This anchor-based formulation allows SSD to generate multiple object hypotheses efficiently across different feature levels.

The scale and aspect ratio configuration of default boxes strongly influences SSD performance. If the predefined boxes do not adequately represent the shapes and sizes of objects in the training dataset, the detector may struggle to produce accurate localization predictions. Small objects, elongated components, and unusually shaped objects can be particularly sensitive to anchor configuration. Therefore, default box design should reflect the geometric distribution of objects expected in the target application.

SSD generally assigns ground-truth objects to default boxes according to Intersection over Union. Boxes with sufficiently high overlap are treated as positive training examples, while other boxes are generally treated as negative examples. Matching strategies may also assign the best-matching default box to each ground-truth object to ensure that every target has at least one positive assignment. This process establishes the training targets required for classification and bounding box regression.

The SSD detection head produces two major types of outputs for each default box. The first output contains confidence scores for the predefined object categories and the background class. The second output contains localization offsets that describe how the default box should be adjusted to match the target object. These predictions are generated independently at multiple feature map locations and then combined into a unified set of candidate detections.

Bounding box regression in SSD typically predicts offsets relative to the center coordinates, width, and height of each default box. Instead of directly predicting absolute image coordinates, the network learns transformations that refine predefined reference boxes. This parameterization provides a structured way to estimate object geometry and allows the model to use default boxes as initial spatial hypotheses. During inference, the predicted offsets are decoded into image-coordinate bounding boxes.

The SSD training objective combines classification and localization losses. Classification loss evaluates whether each default box corresponds to the correct object category or background, while localization loss measures the difference between predicted and ground-truth bounding box coordinates. Smooth L1 Loss is commonly used for localization regression, while a softmax-based classification loss is used for category prediction. The combined objective encourages the network to learn both semantic recognition and spatial accuracy.

A major training challenge in SSD is the imbalance between positive and negative default boxes. Most locations in an image correspond to background rather than actual objects. Consequently, the number of negative examples can greatly exceed the number of positive examples. If all negative boxes contribute equally to the classification objective, the model may become dominated by background predictions. SSD addresses this problem through Hard Negative Mining, which selects a limited number of difficult negative examples for training.

Hard Negative Mining ranks negative default boxes according to their classification loss and retains those that are most difficult to distinguish from foreground objects. This prevents the large number of easy background examples from overwhelming the learning process. A commonly used strategy maintains a fixed ratio between negative and positive training examples, often using up to three negative examples for every positive example. This balancing mechanism helps the network focus on informative background regions while preserving computational efficiency.

After the network generates predictions, SSD applies confidence thresholding and Non-Maximum Suppression to produce the final detection results. Predictions with confidence scores below a specified threshold are removed. The remaining boxes are compared according to their Intersection over Union, and highly overlapping detections belonging to the same category are suppressed. This post-processing stage reduces duplicate predictions and produces a more concise set of detected objects.

SSD became widely recognized for its ability to provide a favorable balance between detection accuracy and inference speed. Its single-stage prediction process avoids the computational overhead associated with external region proposal algorithms. The use of multiple feature maps also improves its ability to detect objects at different scales. These characteristics make SSD suitable for embedded vision, mobile applications, industrial inspection, and other environments where computational resources and response time are important considerations.

However, SSD has limitations, particularly when detecting very small objects. Although it uses multiple feature maps, the spatial resolution of its prediction layers may still be insufficient for objects occupying only a small number of pixels. Early feature maps may also contain relatively weak semantic information, which can make small object recognition difficult. The balance between feature resolution and semantic strength therefore remains a central architectural challenge.

The performance of SSD is also influenced by its default box configuration and feature extraction architecture. Poorly matched anchor scales or aspect ratios can reduce the number of effective positive matches during training. Furthermore, the use of predefined default boxes introduces additional hyperparameters that must be selected or adjusted according to the dataset. These characteristics motivated subsequent research into improved feature representations, more effective training objectives, and alternative detection architectures.

RetinaNet was introduced to address a major limitation of one-stage object detectors: the extreme imbalance between foreground and background examples during training. Although one-stage detectors such as SSD offer efficient inference, they often generate a large number of candidate predictions, most of which correspond to background. This imbalance can cause conventional classification losses to be dominated by easy negative examples, limiting the learning effectiveness of the detector.

The central contribution of RetinaNet is Focal Loss, a classification loss function designed to reduce the influence of well-classified examples and emphasize difficult predictions. Instead of treating every training example equally, Focal Loss dynamically adjusts the contribution of each example according to its classification confidence. Easy examples that the model already classifies correctly receive lower loss weights, while difficult examples and misclassified objects retain greater influence during optimization.

The motivation behind Focal Loss comes from the observation that a large number of easy background examples can overwhelm the relatively small number of foreground examples. Even when each negative example contributes only a small loss, their combined contribution may dominate the total training objective. This problem is particularly significant in dense object detection, where predictions are generated at many spatial positions and across multiple anchor configurations.

Focal Loss modifies the standard cross-entropy loss by introducing a modulating factor based on the predicted probability assigned to the ground-truth class. For a correctly classified example, the predicted probability is high, causing the modulating factor to reduce its contribution. For a difficult or incorrectly classified example, the predicted probability is lower, so its loss contribution remains comparatively significant. This mechanism allows RetinaNet to focus more effectively on challenging object and background examples.

The mathematical formulation of Focal Loss includes two important parameters. The focusing parameter gamma controls how strongly the loss contribution of easy examples is reduced. A larger gamma places greater emphasis on difficult examples, while a value of zero reduces Focal Loss to a standard cross-entropy formulation with the applicable class weighting. The balancing parameter alpha adjusts the relative importance of positive and negative examples. Together, these parameters provide control over the learning behavior under severe foreground-background imbalance.

Unlike SSD, which commonly addresses imbalance through Hard Negative Mining, RetinaNet uses Focal Loss to modify the optimization objective directly. This eliminates the need to select a fixed subset of difficult negative examples as the primary imbalance-control mechanism. The network can instead learn from dense predictions while automatically reducing the influence of easy background locations. This approach contributed significantly to improving the accuracy of one-stage detection architectures.

RetinaNet also introduces a Feature Pyramid Network as an important architectural component. The FPN combines feature maps from different backbone stages to generate semantically enriched representations at multiple spatial resolutions. Its top-down pathway and lateral connections allow high-level semantic information to be integrated with high-resolution spatial features. This structure provides a strong foundation for detecting small, medium-sized, and large objects within a unified framework.

The RetinaNet backbone is typically based on a deep convolutional network such as ResNet. The backbone produces hierarchical feature representations, which are subsequently processed by the Feature Pyramid Network. The resulting pyramid contains multiple feature levels, commonly identified as P3, P4, P5, P6, and P7. These levels represent progressively different spatial resolutions and receptive field characteristics, enabling the detector to process objects across a wide range of sizes.

The feature pyramid levels are constructed through combinations of top-down upsampling and lateral feature connections. Deeper feature maps provide strong semantic information, while shallower feature maps preserve higher spatial resolution. Their integration produces representations that are both spatially informative and semantically meaningful. This multi-scale feature design is one of the major reasons RetinaNet achieves strong detection performance across object categories with varying dimensions.

RetinaNet uses two separate subnetworks attached to each feature pyramid level. The classification subnet predicts the probability that an object belongs to each predefined category, while the box regression subnet predicts bounding box coordinate adjustments. These subnetworks share the same general architectural structure across pyramid levels, allowing consistent prediction processing at different spatial resolutions. Their parameters are typically shared across the pyramid levels, reducing unnecessary model complexity.

The classification subnet generally consists of several convolutional layers followed by an output layer that produces category-specific predictions. Its purpose is to identify the semantic category associated with each anchor location. The regression subnet follows a similar structure but generates coordinate adjustments for bounding boxes. Separating these two prediction pathways allows each subnet to specialize in its respective task while benefiting from the common feature representations produced by the backbone and FPN.

RetinaNet uses anchor boxes with different scales and aspect ratios at each feature pyramid level. The anchor configurations are designed to represent objects across a wide range of spatial dimensions. Each anchor receives classification predictions and bounding box regression outputs. During training, anchors are matched with ground-truth objects according to their Intersection over Union values, establishing positive and negative training examples for the classification and regression objectives.

The regression branch in RetinaNet typically uses a Smooth L1 Loss or a related bounding box regression objective. This loss measures the difference between predicted coordinate adjustments and the target adjustments required to align anchors with ground-truth objects. The classification branch uses Focal Loss to address foreground-background imbalance. Combining these objectives enables RetinaNet to optimize semantic recognition and localization accuracy while maintaining effective learning under dense prediction conditions.

The multi-scale design of RetinaNet is particularly valuable for applications involving substantial variation in object size. Small objects can be processed using high-resolution feature levels, while larger objects are associated with deeper pyramid levels. The use of semantically enriched features at each scale helps improve recognition quality, especially for objects that might otherwise be difficult to identify using shallow feature maps alone.

RetinaNet demonstrated that one-stage object detectors could achieve accuracy comparable to strong two-stage detectors while retaining the efficiency advantages of dense prediction. Before RetinaNet, two-stage architectures such as Faster R-CNN were often considered more accurate because region proposal mechanisms provided a more selective object detection process. RetinaNet showed that carefully designed feature pyramids and effective loss functions could substantially narrow this performance gap.

SSD and RetinaNet share the fundamental principle of dense, single-stage prediction, but their architectural priorities differ. SSD emphasizes efficient multi-scale prediction using default boxes and additional convolutional feature maps. RetinaNet combines a feature pyramid with separate classification and regression subnetworks and uses Focal Loss to address class imbalance. These differences influence their training strategies, computational characteristics, and performance across different object detection tasks.

From a computational perspective, SSD is designed to provide relatively straightforward and efficient inference. Its additional convolutional feature layers and prediction heads can be implemented with comparatively simple operations. RetinaNet introduces a more sophisticated feature pyramid and classification mechanism, which may increase computational requirements. However, its improved feature integration and training objective can provide higher detection quality, particularly when handling complex datasets and challenging object distributions.

In industrial computer vision, SSD can be useful for applications requiring fast object localization and moderate computational resources. Examples include identifying products on conveyor belts, locating components in manufacturing environments, and detecting objects in embedded inspection systems. RetinaNet can be more suitable when the dataset contains substantial foreground-background imbalance, small objects, or complex visual conditions that require stronger multi-scale feature representations.

In robotics and autonomous perception, both architectures can support object recognition for navigation, obstacle detection, and environmental understanding. SSD may be attractive for resource-constrained edge devices where processing speed is a primary requirement. RetinaNet may provide advantages when more reliable detection across different object scales is necessary and sufficient computational resources are available. The final choice depends on the operational environment, hardware platform, object distribution, and acceptable inference latency.

Evaluation of SSD and RetinaNet should consider more than mean Average Precision alone. Precision and recall provide complementary information about false detections and missed objects. Average Precision at different Intersection over Union thresholds reveals how localization quality changes as evaluation requirements become stricter. In addition, inference latency, throughput, model size, memory consumption, and hardware utilization are important when comparing these architectures for practical deployment.

Training configuration also plays a significant role in their performance. Input image resolution determines the amount of spatial information available for detecting small objects. Data augmentation can improve robustness to changes in scale, orientation, illumination, and object appearance. Learning rate schedules, batch size, optimization methods, and the selection of pretrained backbones also influence convergence and generalization. Consistent training and evaluation protocols are necessary to make meaningful comparisons between SSD and RetinaNet.

The development of SSD and RetinaNet represents an important stage in the evolution of one-stage object detection. SSD demonstrated how multi-scale convolutional feature maps and default boxes could enable efficient dense prediction in a single forward pass. RetinaNet further showed how improved feature pyramids and Focal Loss could overcome major training difficulties associated with foreground-background imbalance. Together, these architectures established important design principles for efficient and accurate object detection and provided a foundation for subsequent developments in modern detection systems.

단일 단계 멀티박스 검출기(Single Shot MultiBox Detector, SSD)와 RetinaNet은 효율적인 추론과 정확한 객체 위치 추정을 동시에 추구하는 중요한 1단계 객체 탐지 아키텍처(One-Stage Object Detection Architecture)이다. 먼저 후보 객체 영역을 생성한 다음 이를 분류하는 Faster R-CNN과 같은 2단계 탐지기(Two-Stage Detector)와 달리, 이러한 아키텍처는 합성곱 특징 맵(Convolutional Feature Map)으로부터 객체 범주와 바운딩 박스 좌표를 직접 예측한다. 이들의 설계는 별도의 영역 제안 네트워크(Region Proposal Network) 없이 통합된 예측 과정을 통해 객체 탐지를 수행할 수 있음을 보여준다.

단일 단계 멀티박스 검출기(SSD)는 실시간 응용 분야에 필요한 계산 효율성을 유지하면서 깊은 합성곱 신경망의 객체 탐지 정확도를 결합하기 위해 개발되었다. 핵심 원리는 네트워크를 한 번 순전파(Forward Pass)하는 과정에서 객체 분류와 위치 추정을 동시에 수행하는 것이다. SSD는 외부 영역 제안 단계를 제거하고 서로 다른 공간 해상도를 가진 여러 특징 맵에서 직접 예측을 생성한다. 이러한 설계를 통해 비교적 높은 추론 속도를 유지하면서 다양한 크기의 객체를 탐지할 수 있다.

SSD는 일반적으로 합성곱 백본(Convolutional Backbone)과 공간 해상도를 점진적으로 감소시키는 여러 추가 합성곱 계층으로 구성된다. 백본은 입력 이미지에서 계층적인 시각적 특징을 추출하며, 추가 계층은 객체 예측에 적합한 특징 맵을 생성한다. 일반적인 백본으로는 VGG 기반 아키텍처와 충분한 표현 능력을 제공하는 다른 CNN 구조가 사용된다. 전체 네트워크는 여러 특징 맵을 출력하며, 각 특징 맵은 서로 다른 크기 범위의 객체를 탐지하는 역할을 담당한다.

SSD의 핵심적인 특징은 탐지를 위해 여러 특징 맵을 사용한다는 점이다. 초기 특징 맵은 상대적으로 높은 공간 해상도를 가지며 객체 위치에 관한 세밀한 정보를 보존한다. 이러한 특징 맵은 작은 객체를 탐지하는 데 특히 유용하다. 더 깊은 특징 맵은 공간 해상도가 낮지만 더욱 강력한 의미적 표현(Semantic Representation)을 포함하므로 큰 객체를 인식하는 데 적합하다. 여러 특징 수준의 예측을 결합함으로써 SSD는 하나의 이미지 안에서 객체 크기가 크게 달라지는 상황을 처리할 수 있다.

다중 스케일 탐지 전략(Multi-Scale Detection Strategy)은 합성곱 신경망이 학습하는 계층적 표현과 밀접하게 관련되어 있다. 이미지가 백본을 통과하면서 공간적 차원은 점진적으로 감소하고 의미적 추상화(Semantic Abstraction)는 증가한다. SSD는 가장 깊은 특징 맵에만 의존하지 않고 이러한 계층적 구조를 활용한다. 선택된 각 특징 맵은 최종 탐지 출력에 예측 결과를 제공하며, 이를 통해 탐지기는 국소적인 공간 세부 정보와 고수준 의미 정보를 결합할 수 있다.

SSD는 탐지 특징 맵의 각 공간적 위치에서 사전 정의된 기본 박스(Default Box)를 사용하며, 이러한 박스는 일반적으로 앵커 박스(Anchor Box)라고도 불린다. 기본 박스는 서로 다른 기하학적 특성을 가진 객체를 표현하기 위해 다양한 크기와 종횡비(Aspect Ratio)를 가진다. 네트워크는 각 기본 박스에 대해 범주별 신뢰도 점수와 사전 정의된 기준 박스에 대한 좌표 오프셋(Coordinate Offset)을 예측한다. 이러한 앵커 기반 표현 방식은 서로 다른 특징 수준에서 여러 객체 가설을 효율적으로 생성할 수 있도록 한다.

기본 박스의 크기와 종횡비 설정은 SSD의 성능에 큰 영향을 미친다. 사전에 정의된 박스가 학습 데이터셋에 포함된 객체의 형태와 크기를 충분히 표현하지 못하면 정확한 위치 추정 결과를 생성하는 데 어려움이 발생할 수 있다. 작은 객체, 길쭉한 부품, 특이한 형태의 객체는 앵커 설정에 특히 민감할 수 있다. 따라서 기본 박스 설계는 목표 응용 분야에서 예상되는 객체의 기하학적 분포를 반영해야 한다.

SSD는 일반적으로 합집합 대비 교집합(Intersection over Union, IoU)을 기준으로 정답 객체를 기본 박스에 할당한다. 충분히 높은 중첩도를 가진 박스는 양성 학습 예제(Positive Training Example)로 처리되며, 나머지 박스는 일반적으로 음성 학습 예제(Negative Training Example)로 처리된다. 또한 모든 정답 객체가 적어도 하나의 양성 할당을 갖도록 가장 높은 매칭 점수를 가진 기본 박스를 지정하는 전략을 사용할 수 있다. 이 과정은 분류와 바운딩 박스 회귀를 수행하는 데 필요한 학습 목표를 설정한다.

SSD의 탐지 헤드(Detection Head)는 각 기본 박스에 대해 두 가지 주요 유형의 출력을 생성한다. 첫 번째 출력은 사전에 정의된 객체 범주와 배경 클래스에 대한 신뢰도 점수를 포함한다. 두 번째 출력은 기본 박스를 대상 객체에 맞게 조정하는 위치 추정 오프셋을 포함한다. 이러한 예측은 여러 특징 맵 위치에서 독립적으로 생성된 다음 하나의 통합된 후보 탐지 집합으로 결합된다.

SSD의 바운딩 박스 회귀(Bounding Box Regression)는 일반적으로 각 기본 박스의 중심 좌표, 너비, 높이를 기준으로 오프셋을 예측한다. 네트워크는 절대적인 이미지 좌표를 직접 예측하는 대신 사전에 정의된 기준 박스를 보정하는 변환값을 학습한다. 이러한 파라미터화(Parameterization)는 객체의 기하학적 구조를 추정하기 위한 체계적인 방법을 제공하며, 기본 박스를 초기 공간 가설로 활용할 수 있도록 한다. 추론 과정에서는 예측된 오프셋을 디코딩하여 이미지 좌표계의 바운딩 박스로 변환한다.

SSD의 학습 목적 함수(Training Objective)는 분류 손실(Classification Loss)과 위치 추정 손실(Localization Loss)을 결합한다. 분류 손실은 각 기본 박스가 올바른 객체 범주 또는 배경에 해당하는지를 평가하며, 위치 추정 손실은 예측된 바운딩 박스 좌표와 정답 좌표 사이의 차이를 측정한다. 위치 추정 회귀에는 일반적으로 Smooth L1 Loss가 사용되며, 범주 예측에는 소프트맥스 기반 분류 손실(Softmax-Based Classification Loss)이 사용된다. 결합된 목적 함수는 네트워크가 의미적 인식과 공간적 정확도를 모두 학습하도록 유도한다.

SSD 학습에서 주요한 문제 중 하나는 양성 기본 박스와 음성 기본 박스 사이의 불균형이다. 이미지 내 대부분의 위치는 실제 객체가 아니라 배경에 해당한다. 따라서 음성 예제의 수가 양성 예제보다 훨씬 많을 수 있다. 모든 음성 박스가 분류 목적 함수에 동일하게 기여한다면 모델은 배경 예측에 지나치게 집중할 수 있다. SSD는 이러한 문제를 해결하기 위해 하드 네거티브 마이닝(Hard Negative Mining)을 사용하여 학습 과정에서 제한된 수의 어려운 음성 예제를 선택한다.

하드 네거티브 마이닝은 분류 손실을 기준으로 음성 기본 박스의 순위를 정하고, 전경 객체와 구별하기 가장 어려운 음성 예제만 학습에 포함한다. 이를 통해 쉽게 구분되는 다수의 배경 예제가 학습 과정을 지배하는 것을 방지한다. 일반적으로 양성 예제와 음성 예제 사이에 고정된 비율을 유지하는 전략이 사용되며, 양성 예제 하나당 최대 세 개의 음성 예제를 선택하는 방식이 대표적이다. 이러한 균형 조정 메커니즘은 계산 효율성을 유지하면서 정보량이 높은 배경 영역에 집중할 수 있도록 한다.

네트워크가 예측을 생성한 후 SSD는 신뢰도 임계값(Confidence Thresholding)과 비최대 억제(Non-Maximum Suppression, NMS)를 적용하여 최종 탐지 결과를 생성한다. 지정된 임계값보다 낮은 신뢰도 점수를 가진 예측은 제거된다. 남은 박스는 합집합 대비 교집합을 기준으로 비교되며, 동일한 범주에 속하면서 중첩도가 높은 탐지 결과는 억제된다. 이러한 후처리(Post-Processing) 단계는 중복 예측을 줄이고 더욱 간결한 객체 탐지 결과를 생성한다.

SSD는 탐지 정확도와 추론 속도 사이에서 유리한 균형을 제공하는 능력으로 널리 알려지게 되었다. 단일 단계 예측 과정은 외부 영역 제안 알고리즘과 관련된 계산 오버헤드를 제거한다. 또한 여러 특징 맵을 사용하는 방식은 서로 다른 크기의 객체를 탐지하는 능력을 향상시킨다. 이러한 특성으로 인해 SSD는 임베디드 비전(Embedded Vision), 모바일 응용 분야, 산업 검사(Industrial Inspection), 계산 자원과 응답 시간이 중요한 기타 환경에 적합하다.

그러나 SSD는 특히 매우 작은 객체를 탐지할 때 한계를 가진다. 여러 특징 맵을 사용하더라도 예측 계층의 공간 해상도가 수 픽셀만 차지하는 객체를 탐지하기에는 여전히 부족할 수 있다. 초기 특징 맵은 상대적으로 약한 의미적 정보를 포함할 수 있으며, 이로 인해 작은 객체를 인식하는 것이 어려워질 수 있다. 따라서 특징 해상도와 의미적 표현 능력 사이의 균형은 여전히 중요한 아키텍처 설계 과제이다.

SSD의 성능은 기본 박스 설정과 특징 추출 아키텍처의 영향도 받는다. 앵커의 크기나 종횡비가 적절하게 설정되지 않으면 학습 과정에서 효과적인 양성 매칭의 수가 감소할 수 있다. 또한 사전 정의된 기본 박스를 사용하기 때문에 데이터셋에 따라 선택하거나 조정해야 하는 추가적인 하이퍼파라미터(Hyperparameter)가 발생한다. 이러한 특성은 향상된 특징 표현, 더욱 효과적인 학습 목적 함수, 대안적인 탐지 아키텍처에 관한 후속 연구를 촉진했다.

RetinaNet은 1단계 객체 탐지기의 주요 한계인 학습 과정에서의 극심한 전경과 배경 예제 불균형을 해결하기 위해 도입되었다. SSD와 같은 1단계 탐지기는 효율적인 추론을 제공하지만, 일반적으로 많은 수의 후보 예측을 생성하며 그중 대부분은 배경에 해당한다. 이러한 불균형은 기존 분류 손실이 쉽게 분류되는 음성 예제에 의해 지배되도록 만들 수 있으며, 결과적으로 탐지기의 학습 효율성을 제한한다.

RetinaNet의 핵심적인 기여는 어려운 예측에 집중하고 올바르게 분류된 쉬운 예제의 영향력을 줄이도록 설계된 분류 손실 함수인 포컬 로스(Focal Loss)이다. 포컬 로스는 모든 학습 예제를 동일하게 취급하는 대신 예측 신뢰도에 따라 각 예제의 손실 기여도를 동적으로 조정한다. 모델이 이미 정확하게 분류하는 쉬운 예제는 더 낮은 손실 가중치를 부여받으며, 어려운 예제와 오분류된 객체는 최적화 과정에서 상대적으로 더 큰 영향력을 유지한다.

포컬 로스의 개발 배경에는 다수의 쉬운 배경 예제가 상대적으로 적은 전경 예제를 압도할 수 있다는 관찰이 있다. 각각의 음성 예제가 작은 손실만 발생시키더라도 그 수가 많으면 전체 학습 목적 함수에 미치는 영향이 지배적일 수 있다. 이러한 문제는 많은 공간적 위치와 여러 앵커 구성을 대상으로 예측을 생성하는 밀집 객체 탐지(Dense Object Detection)에서 특히 중요하다.

포컬 로스는 정답 클래스에 할당된 예측 확률을 기반으로 하는 조절 인자(Modulating Factor)를 추가하여 표준 교차 엔트로피 손실(Standard Cross-Entropy Loss)을 수정한다. 올바르게 분류된 예제는 예측 확률이 높기 때문에 조절 인자가 손실 기여도를 감소시킨다. 반면 어려운 예제나 잘못 분류된 예제는 예측 확률이 낮으므로 손실 기여도가 상대적으로 크게 유지된다. 이러한 메커니즘을 통해 RetinaNet은 어려운 객체와 배경 예제에 더욱 효과적으로 집중할 수 있다.

포컬 로스의 수학적 표현에는 두 가지 중요한 파라미터가 포함된다. 집중 파라미터(Focusing Parameter) 감마(Gamma)는 쉬운 예제의 손실 기여도를 얼마나 강하게 감소시킬지를 제어한다. 감마 값이 커지면 어려운 예제에 더 큰 비중이 부여되며, 값이 0이면 적용되는 클래스 가중치를 제외하고 표준 교차 엔트로피 손실과 동일한 형태가 된다. 균형 파라미터(Balancing Parameter) 알파(Alpha)는 양성 예제와 음성 예제의 상대적인 중요도를 조정한다. 이 두 파라미터는 심각한 전경과 배경 불균형 상황에서 학습 동작을 제어할 수 있도록 한다.

하드 네거티브 마이닝으로 불균형을 해결하는 SSD와 달리 RetinaNet은 포컬 로스를 통해 최적화 목적 함수 자체를 수정한다. 이를 통해 불균형을 제어하기 위한 주요 메커니즘으로 고정된 수의 어려운 음성 예제를 선택할 필요가 없어진다. 대신 네트워크는 밀집 예측으로부터 학습하면서 쉬운 배경 위치의 영향력을 자동으로 감소시킬 수 있다. 이러한 접근 방식은 1단계 탐지 아키텍처의 정확도를 향상시키는 데 크게 기여했다.

RetinaNet은 중요한 아키텍처 구성 요소로 특징 피라미드 네트워크(Feature Pyramid Network, FPN)도 도입한다. FPN은 서로 다른 백본 단계의 특징 맵을 결합하여 여러 공간 해상도에서 의미적으로 강화된 표현을 생성한다. 하향식 경로(Top-Down Pathway)와 측면 연결(Lateral Connection)은 고수준 의미 정보를 고해상도 공간 특징과 통합할 수 있도록 한다. 이러한 구조는 하나의 통합된 프레임워크 안에서 작은 객체, 중간 크기 객체, 큰 객체를 탐지하기 위한 강력한 기반을 제공한다.

RetinaNet의 백본은 일반적으로 ResNet과 같은 깊은 합성곱 신경망을 기반으로 한다. 백본은 계층적인 특징 표현을 생성하며, 이러한 표현은 이후 특징 피라미드 네트워크에서 처리된다. 생성되는 특징 피라미드는 일반적으로 P3, P4, P5, P6, P7로 식별되는 여러 특징 수준을 포함한다. 이러한 수준은 점진적으로 달라지는 공간 해상도와 수용 영역(Receptive Field) 특성을 나타내며, 탐지기가 다양한 크기의 객체를 처리할 수 있도록 한다.

특징 피라미드 수준은 하향식 업샘플링(Top-Down Upsampling)과 측면 특징 연결을 조합하여 구성된다. 깊은 특징 맵은 강력한 의미적 정보를 제공하며, 얕은 특징 맵은 더 높은 공간 해상도를 보존한다. 이들의 통합을 통해 공간적으로 유용하면서도 의미적으로 풍부한 표현이 생성된다. 이러한 다중 스케일 특징 설계는 RetinaNet이 크기가 서로 다른 객체 범주 전반에서 우수한 탐지 성능을 달성하는 주요 이유 중 하나이다.

RetinaNet은 각 특징 피라미드 수준에 연결된 두 개의 독립적인 서브네트워크(Subnetwork)를 사용한다. 분류 서브네트워크(Classification Subnet)는 객체가 사전에 정의된 각 범주에 속할 확률을 예측하며, 박스 회귀 서브네트워크(Box Regression Subnet)는 바운딩 박스 좌표 조정값을 예측한다. 이러한 서브네트워크는 서로 다른 공간 해상도에서도 일관된 예측 처리를 수행할 수 있도록 피라미드 수준 전체에서 동일한 기본 아키텍처 구조를 사용한다. 일반적으로 피라미드 수준 사이에서 파라미터를 공유하여 불필요한 모델 복잡도를 줄인다.

분류 서브네트워크는 일반적으로 여러 합성곱 계층과 범주별 예측을 생성하는 출력 계층으로 구성된다. 이 네트워크의 목적은 각 앵커 위치와 관련된 의미적 범주를 식별하는 것이다. 회귀 서브네트워크도 유사한 구조를 따르지만 바운딩 박스의 좌표 조정값을 생성한다. 이러한 두 예측 경로를 분리하면 백본과 FPN이 생성한 공통 특징 표현을 활용하면서 각 서브네트워크가 담당하는 작업에 특화될 수 있다.

RetinaNet은 각 특징 피라미드 수준에서 서로 다른 크기와 종횡비를 가진 앵커 박스를 사용한다. 앵커 구성은 다양한 공간적 크기의 객체를 표현하도록 설계된다. 각 앵커는 분류 예측과 바운딩 박스 회귀 출력을 받는다. 학습 과정에서 앵커는 합집합 대비 교집합 값을 기준으로 정답 객체와 매칭되며, 이를 통해 분류 및 회귀 목적 함수에 필요한 양성 및 음성 학습 예제가 설정된다.

RetinaNet의 회귀 분기는 일반적으로 Smooth L1 Loss 또는 이와 관련된 바운딩 박스 회귀 목적 함수를 사용한다. 이 손실은 앵커를 정답 객체에 정렬하기 위해 필요한 목표 조정값과 예측된 좌표 조정값 사이의 차이를 측정한다. 분류 분기는 클래스 불균형을 해결하기 위해 포컬 로스를 사용한다. 이러한 목적 함수의 결합을 통해 RetinaNet은 밀집 예측 환경에서도 효과적인 학습을 유지하면서 의미적 인식과 위치 추정 정확도를 최적화할 수 있다.

RetinaNet의 다중 스케일 설계는 객체 크기의 변화가 큰 응용 분야에서 특히 유용하다. 작은 객체는 고해상도 특징 수준을 사용하여 처리할 수 있으며, 큰 객체는 더 깊은 피라미드 수준에 할당된다. 각 스케일에서 의미적으로 강화된 특징을 사용하면 인식 품질을 향상시킬 수 있으며, 특히 얕은 특징 맵만으로는 식별하기 어려운 객체를 탐지하는 데 도움이 된다.

RetinaNet은 1단계 객체 탐지기가 밀집 예측의 효율성 이점을 유지하면서도 강력한 2단계 탐지기와 유사한 정확도를 달성할 수 있음을 보여주었다. RetinaNet이 등장하기 전에는 영역 제안 메커니즘이 더욱 선별적인 객체 탐지 과정을 제공한다는 이유로 Faster R-CNN과 같은 2단계 아키텍처가 더 높은 정확도를 제공하는 것으로 여겨지는 경우가 많았다. RetinaNet은 신중하게 설계된 특징 피라미드와 효과적인 손실 함수를 통해 이러한 성능 격차를 상당히 줄일 수 있음을 입증했다.

SSD와 RetinaNet은 밀집된 1단계 예측이라는 기본 원리를 공유하지만 아키텍처 설계의 우선순위는 서로 다르다. SSD는 기본 박스와 추가 합성곱 특징 맵을 사용하여 효율적인 다중 스케일 예측을 강조한다. RetinaNet은 특징 피라미드와 분리된 분류 및 회귀 서브네트워크를 결합하고, 포컬 로스를 사용하여 클래스 불균형을 해결한다. 이러한 차이는 학습 전략, 계산 특성, 다양한 객체 탐지 작업에서의 성능에 영향을 미친다.

계산 관점에서 SSD는 비교적 단순하고 효율적인 추론을 제공하도록 설계되었다. 추가 합성곱 특징 계층과 예측 헤드는 비교적 간단한 연산으로 구현할 수 있다. RetinaNet은 더욱 정교한 특징 피라미드와 분류 메커니즘을 도입하므로 계산 요구량이 증가할 수 있다. 그러나 향상된 특징 통합과 학습 목적 함수를 통해 복잡한 데이터셋과 탐지하기 어려운 객체 분포를 처리할 때 더 높은 탐지 품질을 제공할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 SSD는 빠른 객체 위치 추정과 적절한 수준의 계산 자원이 필요한 응용 분야에 유용하다. 컨베이어 벨트 위의 제품 식별, 제조 환경에서의 부품 위치 파악, 임베디드 검사 시스템(Embedded Inspection System)의 객체 탐지 등이 대표적인 사례이다. 반면 RetinaNet은 전경과 배경 사이의 불균형이 크거나 작은 객체가 많고, 복잡한 시각적 조건으로 인해 더욱 강력한 다중 스케일 특징 표현이 필요한 경우에 더 적합할 수 있다.

로보틱스(Robotics)와 자율 인식(Autonomous Perception) 분야에서 두 아키텍처는 내비게이션(Navigation), 장애물 탐지(Obstacle Detection), 환경 이해(Environmental Understanding)를 위한 객체 인식을 지원할 수 있다. SSD는 처리 속도가 주요 요구 사항인 계산 자원이 제한된 엣지 장치(Edge Device)에 적합할 수 있다. RetinaNet은 충분한 계산 자원이 확보되어 있고 다양한 객체 크기에 걸쳐 더욱 신뢰할 수 있는 탐지가 필요한 경우 이점을 제공할 수 있다. 최종적인 선택은 운영 환경, 하드웨어 플랫폼, 객체 분포, 허용 가능한 추론 지연 시간에 따라 달라진다.

SSD와 RetinaNet을 평가할 때는 평균 평균 정밀도(Mean Average Precision, mAP)만 고려해서는 안 된다. 정밀도(Precision)와 재현율(Recall)은 오탐(False Positive)과 미탐(False Negative)에 관한 상호 보완적인 정보를 제공한다. 서로 다른 합집합 대비 교집합 임계값에서의 평균 정밀도(Average Precision)는 평가 요구 사항이 엄격해짐에 따라 위치 추정 품질이 어떻게 변화하는지 보여준다. 또한 실제 배포를 위한 아키텍처 비교에서는 추론 지연 시간, 처리량(Throughput), 모델 크기, 메모리 사용량, 하드웨어 활용률도 중요하다.

학습 설정(Training Configuration) 역시 두 모델의 성능에 중요한 영향을 미친다. 입력 이미지 해상도는 작은 객체를 탐지하는 데 사용할 수 있는 공간 정보의 양을 결정한다. 데이터 증강(Data Augmentation)은 크기, 방향, 조명, 객체 외형의 변화에 대한 강건성을 향상시킬 수 있다. 학습률 스케줄(Learning Rate Schedule), 배치 크기(Batch Size), 최적화 방법(Optimization Method), 사전 학습된 백본의 선택도 수렴과 일반화에 영향을 미친다. SSD와 RetinaNet을 의미 있게 비교하려면 일관된 학습 및 평가 프로토콜을 적용해야 한다.

SSD와 RetinaNet의 발전은 1단계 객체 탐지의 진화 과정에서 중요한 단계를 나타낸다. SSD는 다중 스케일 합성곱 특징 맵과 기본 박스를 통해 한 번의 순전파로 효율적인 밀집 예측을 수행할 수 있음을 보여주었다. RetinaNet은 향상된 특징 피라미드와 포컬 로스를 통해 전경과 배경의 불균형과 관련된 주요 학습 문제를 해결할 수 있음을 입증했다. 이 두 아키텍처는 효율적이고 정확한 객체 탐지를 위한 중요한 설계 원칙을 확립했으며, 이후 현대적인 객체 탐지 시스템의 발전을 위한 기반을 제공했다.

## 10.04 YOLO Family Overview

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

The YOLO family represents one of the most influential developments in modern real-time object detection. YOLO, which stands for You Only Look Once, introduced a unified detection approach that predicts object categories and bounding box coordinates directly from an input image in a single forward pass. Unlike traditional two-stage detectors that generate candidate regions before performing classification and localization, YOLO treats object detection as a unified prediction problem. This design significantly reduces processing overhead and enables high-speed visual recognition.

The original YOLO architecture was introduced to address the computational limitations of region-based object detection methods. Earlier approaches such as R-CNN and Fast R-CNN relied on region proposal algorithms that introduced additional processing stages. Although these methods achieved strong detection accuracy, their sequential processing structures limited real-time performance. YOLO demonstrated that an entire image could be processed as a single input to a neural network, allowing object detection to be performed through one integrated computational process.

The fundamental principle of YOLO is to formulate object detection as a direct mapping from image pixels to structured detection predictions. The network receives an image and produces a collection of bounding boxes, class probabilities, and confidence estimates. Each prediction represents a possible object within the image. Because classification and localization are performed simultaneously, the architecture avoids the separate region proposal and classification stages used by conventional two-stage detection systems.

In the original YOLO formulation, the input image is conceptually divided into a spatial grid. Each grid cell is responsible for predicting objects whose center points fall within that cell. A cell generates bounding box predictions and associated confidence scores, together with class probabilities. These outputs are combined to produce the final object detection results. Although modern YOLO architectures have evolved considerably, this grid-based prediction concept established the original framework for unified real-time detection.

A bounding box prediction in YOLO includes geometric information describing the object\'s center coordinates, width, and height. The confidence score represents the network\'s estimate that the predicted box contains an object and reflects its localization quality. Class probabilities describe the likelihood that the detected object belongs to each predefined category. Combining these values produces category-specific detection confidence, which can be used to rank candidate predictions during inference.

The original YOLO architecture introduced a single convolutional network that simultaneously learned visual feature extraction and object prediction. Its backbone progressively transformed the input image into increasingly abstract feature representations. Fully connected prediction layers then generated the final detection outputs. This design was computationally efficient for its time, although later versions replaced or modified several architectural components to improve feature representation, localization accuracy, and scalability.

One important characteristic of YOLO is its global reasoning capability. Since the network processes the entire image at once, it can use broader contextual information when making detection decisions. This helps distinguish objects from visually similar background patterns and reduces some types of false detections. However, the original grid-based design could struggle with small objects, particularly when multiple objects occupied the same grid cell or when their spatial distribution was highly dense.

The original YOLO architecture also introduced a unified loss function that combined localization, confidence, and classification objectives. Localization loss measured differences between predicted and ground-truth bounding box coordinates. Confidence loss evaluated whether predicted boxes contained objects, while classification loss measured category prediction accuracy. These components were optimized together, allowing the network to learn detection as a single integrated task rather than a collection of independent processing stages.

YOLOv2, also known as YOLO9000, introduced several important improvements to the original architecture. It adopted batch normalization to stabilize training, used higher-resolution input images, and introduced anchor boxes to improve bounding box prediction. Dimension clustering was employed to identify representative anchor shapes from the training dataset. These improvements enhanced localization performance and enabled the network to handle a wider range of object dimensions.

YOLOv2 also introduced a more flexible training strategy that combined detection and classification datasets. This allowed the model to learn detection categories from annotated bounding boxes while benefiting from additional image classification data. The resulting YOLO9000 approach demonstrated that object detection and large-scale classification could be integrated into a broader learning framework. This development expanded the potential category coverage of YOLO-based systems.

YOLOv3 introduced a deeper feature extraction architecture based on Darknet-53. Residual connections improved information flow through the network and enabled effective training of a deeper backbone. One of its most important architectural contributions was multi-scale prediction. Instead of generating detections from a single feature map, YOLOv3 produced predictions at three different spatial resolutions, improving its ability to detect small, medium-sized, and large objects.

The multi-scale prediction mechanism in YOLOv3 used feature pyramid concepts to combine semantic information from deeper layers with spatial information from shallower layers. High-resolution prediction maps were particularly useful for detecting smaller objects, while lower-resolution maps handled larger objects. This improved detection performance across a broader range of object sizes and became an influential design principle in subsequent YOLO architectures.

YOLOv3 also used independent logistic classifiers for multi-label category prediction rather than relying exclusively on a softmax-based classification strategy. This allowed the model to represent situations in which an object could be associated with multiple semantic labels. Its combination of Darknet-53, anchor-based prediction, and multi-scale detection established a strong foundation for practical object detection systems.

YOLOv4 introduced further improvements through a combination of backbone, neck, and training optimization techniques. Its architecture incorporated CSPDarknet53 as the backbone, along with spatial pyramid pooling and path aggregation structures. These components improved feature extraction and multi-scale information integration. YOLOv4 also introduced a collection of training strategies commonly described as Bag of Freebies and Bag of Specials.

Bag of Freebies refers to training improvements that enhance model accuracy without increasing inference cost. Examples include advanced data augmentation, improved loss functions, and optimized training procedures. Bag of Specials refers to architectural modifications that introduce additional computational operations but can improve detection quality. YOLOv4 combined these strategies to achieve a favorable balance between accuracy and computational efficiency.

YOLOv5 became widely adopted because of its accessible implementation, flexible model scaling, and practical deployment ecosystem. It introduced a family of models with different capacities, commonly identified as nano, small, medium, large, and extra-large variants. These configurations allowed developers to select an appropriate balance between inference speed, memory requirements, and detection accuracy. Its PyTorch-based implementation also simplified training, experimentation, and integration into existing development workflows.

YOLOv5 incorporated a CSP-based backbone, a feature aggregation neck, and an anchor-based detection head. It supported multiple image resolutions, automatic anchor configuration, and extensive data augmentation. Its training pipeline included techniques such as mosaic augmentation, which combines multiple training images into a single sample. This helped improve robustness to object scale variation and exposed the network to more diverse spatial arrangements during training.

YOLOv6 focused on industrial deployment and inference efficiency. It introduced hardware-oriented architectural optimization, efficient convolutional structures, and training strategies designed to improve the relationship between model accuracy and processing speed. Its architecture incorporated an EfficientRep backbone and a Rep-PAN neck in relevant versions. Structural re-parameterization allowed certain training-time operations to be combined into simpler inference-time structures, improving execution efficiency.

YOLOv7 introduced the Extended Efficient Layer Aggregation Network, commonly known as E-ELAN, together with architectural and training improvements. Its design emphasized efficient gradient propagation, feature aggregation, and scaling strategies. YOLOv7 also explored model re-parameterization and auxiliary training heads to improve optimization. These techniques contributed to strong performance while maintaining the practical characteristics expected from real-time object detectors.

YOLOv8 introduced a redesigned architecture with an anchor-free detection head and a decoupled prediction structure. Unlike earlier anchor-based YOLO versions, it predicts object locations without relying on predefined anchor boxes. Its head separates classification and bounding box regression into different branches, allowing each task to learn more specialized representations. This design reduces anchor-related configuration requirements and provides a more flexible detection framework.

YOLOv8 also incorporated a modified feature extraction and aggregation structure based on C2f modules and feature pyramid concepts. Its architecture supports several computer vision tasks, including object detection, instance segmentation, image classification, and pose estimation. This broader task support makes YOLOv8 a versatile framework for applications requiring multiple visual perception capabilities within a consistent software ecosystem.

YOLOv9 introduced Programmable Gradient Information and the Generalized Efficient Layer Aggregation Network. These concepts were designed to improve information preservation and gradient propagation through deep neural networks. The architecture addressed information loss associated with conventional feature extraction and network scaling strategies. By improving the flow of useful information during training, YOLOv9 aimed to increase detection accuracy without relying exclusively on larger models or substantially greater computational resources.

YOLOv10 focused on reducing inference overhead by introducing consistent dual assignments for training and an NMS-free inference strategy. Conventional YOLO detectors commonly rely on Non-Maximum Suppression to remove duplicate predictions. YOLOv10 explored architectural and assignment mechanisms that allow the model to produce end-to-end predictions without requiring conventional NMS during inference. This approach reduces post-processing overhead and can improve deployment efficiency.

YOLO11 continued the development of the YOLO ecosystem with improvements to feature extraction, architectural efficiency, and support for multiple vision tasks. Its architecture introduced C3k2 and C2PSA-related design elements in the commonly distributed Ultralytics implementation. These components were intended to improve feature representation and computational efficiency. YOLO11 supports detection, segmentation, classification, pose estimation, and oriented bounding box tasks, providing a broad framework for practical visual applications.

More recent YOLO development has continued to explore end-to-end detection, efficient feature aggregation, improved localization, and deployment-oriented optimization. Because the YOLO name is used by multiple independent research and software projects, model versions should be distinguished by their exact implementation, repository, release, and architecture. A version number alone does not always establish a direct architectural continuation or guarantee identical training and inference behavior across different implementations.

A common architectural pattern across modern YOLO models is the combination of a backbone, a neck, and a detection head. The backbone extracts hierarchical visual features from the input image. The neck combines feature maps across different spatial resolutions, improving the representation of objects with varying sizes. The detection head converts these representations into bounding box and category predictions. Although the internal structures have changed substantially across generations, this modular organization remains a useful framework for understanding the YOLO family.

The backbone is responsible for learning visual patterns ranging from low-level edges and textures to high-level semantic structures. Early YOLO versions used relatively straightforward convolutional networks, while later architectures introduced residual connections, cross-stage partial connections, efficient aggregation structures, and attention-related components. These improvements aim to increase feature quality while controlling parameter count, memory consumption, and computational complexity.

The neck performs multi-scale feature fusion to combine spatial details from high-resolution feature maps with semantic information from deeper representations. Feature Pyramid Networks and Path Aggregation Network concepts have influenced many YOLO architectures. Through top-down and bottom-up feature aggregation, the neck improves the detector\'s ability to recognize objects at different scales. This is particularly important in real-world images containing both nearby large objects and distant small objects.

The detection head generates structured predictions from the feature maps provided by the neck. Depending on the YOLO version, the head may use anchor-based or anchor-free prediction. It generally estimates bounding box coordinates, object confidence or classification scores, and category probabilities. Modern architectures increasingly use decoupled classification and regression branches, allowing semantic recognition and geometric localization to be optimized more independently.

Anchor-based YOLO models use predefined anchor boxes to represent possible object shapes and dimensions. During training, ground-truth bounding boxes are matched to suitable anchors, and the network learns coordinate adjustments relative to these reference boxes. Although this approach provides a structured mechanism for predicting objects with different aspect ratios, it requires appropriate anchor configuration and target assignment strategies. Poorly selected anchors can reduce training effectiveness and localization quality.

Anchor-free YOLO models remove the requirement for predefined anchor boxes and directly estimate object positions and dimensions from feature maps. This approach can simplify model configuration and reduce the number of anchor-related hyperparameters. It also provides flexibility when adapting a detector to datasets with different object distributions. However, anchor-free detection still requires effective positive sample assignment, accurate localization objectives, and careful handling of densely overlapping objects.

Data augmentation plays a major role in the training of YOLO models. Techniques such as random scaling, translation, horizontal flipping, color adjustment, mosaic augmentation, and mixup expose the network to diverse visual conditions. These transformations improve robustness to variations in object appearance, size, orientation, and background. However, augmentation must be selected according to the target application because unrealistic transformations can introduce a mismatch between training data and real operational conditions.

Mosaic augmentation is particularly associated with several YOLO training pipelines. It combines multiple images into a single training sample, creating scenes containing objects at different scales and positions. This increases the diversity of object arrangements within each training batch and can improve small-object detection. It also encourages the network to recognize objects under varied contextual conditions. The augmentation strategy should nevertheless be adjusted carefully because excessive geometric transformations may affect the realism of industrial or safety-critical datasets.

YOLO training generally combines classification, localization, and sometimes objectness-related objectives. Classification loss measures the accuracy of predicted object categories. Bounding box regression loss evaluates the geometric alignment between predicted and ground-truth boxes. Depending on the architecture, objectness loss or other quality estimation objectives may also be included. Modern YOLO implementations often use IoU-based localization losses such as CIoU or related formulations to improve bounding box accuracy.

The choice of localization loss influences how the network learns object geometry. Traditional coordinate-based regression losses evaluate differences between predicted and target box parameters. IoU-based losses directly consider the overlap between predicted and ground-truth bounding boxes. Advanced formulations may additionally account for center distance, aspect ratio, or other geometric relationships. These objectives help improve convergence and provide more meaningful optimization signals for spatial prediction.

YOLO inference typically involves preprocessing, neural network execution, confidence filtering, and post-processing. Input images are resized or letterboxed to match the model\'s expected input dimensions. The network then generates candidate detections across one or more feature levels. Predictions below the confidence threshold are removed, and duplicate detections may be filtered using Non-Maximum Suppression unless the specific architecture supports an NMS-free inference approach.

The confidence threshold determines how selective the detector is when reporting objects. A higher threshold generally reduces false positive predictions but may increase missed detections. A lower threshold can improve recall while increasing false positives. The appropriate threshold depends on the operational requirements. In industrial inspection, missing a defective component may be more costly than reporting an additional candidate, whereas other applications may prioritize precision and a low false alarm rate.

Intersection over Union is commonly used to evaluate bounding box localization quality. Precision and recall measure complementary aspects of detection performance, while Average Precision summarizes the precision-recall relationship across confidence thresholds. Mean Average Precision aggregates performance across object categories and may evaluate several IoU thresholds. These metrics allow different YOLO versions and configurations to be compared under consistent evaluation protocols.

YOLO performance is strongly influenced by input image resolution. Higher resolution preserves more visual details and can improve the detection of small objects, but it also increases memory requirements and computational cost. Lower resolution improves inference speed and may be sufficient for large, visually distinctive objects. Selecting the appropriate image size therefore requires considering object dimensions, camera characteristics, processing hardware, and acceptable detection latency.

Model scaling is another important aspect of the YOLO family. Different model sizes provide different combinations of depth, width, and computational complexity. Smaller variants are generally designed for edge devices and real-time applications with limited resources, while larger variants provide greater representational capacity for demanding detection tasks. The appropriate model should be selected through measured evaluation rather than parameter count alone.

Hardware acceleration is essential for deploying YOLO models in production environments. GPU-based inference can provide high throughput, while embedded platforms may require specialized optimization through TensorRT, ONNX Runtime, or other inference engines. Quantization and reduced numerical precision can further improve efficiency, although their effects on detection accuracy must be measured. Deployment performance depends on the complete processing pipeline, not only the neural network\'s theoretical computational complexity.

In industrial computer vision, YOLO models are widely applicable to product detection, component localization, defect inspection, packaging verification, and automated sorting. A conveyor belt inspection system, for example, may use YOLO to identify individual products and locate their bounding boxes before subsequent classification or measurement. The detector can operate as an independent perception component or as part of a larger multi-stage inspection pipeline that integrates tracking, classification, and regression.

For robotic systems, YOLO can provide object locations that support navigation, obstacle detection, and manipulation planning. However, a two-dimensional bounding box does not directly provide accurate three-dimensional object coordinates. Robotic applications may therefore combine YOLO predictions with depth cameras, stereo vision, LiDAR, or geometric calibration. Object tracking can also associate detections across consecutive frames, providing more stable information for motion estimation and interaction.

In autonomous mobile robots, detection reliability must be considered together with latency, temporal consistency, and environmental robustness. A model that achieves high benchmark accuracy may still be unsuitable if its inference time exceeds the available perception cycle. Motion blur, illumination changes, occlusion, and unusual object orientations can also reduce detection reliability. Real-world validation should therefore include representative operating conditions and continuous system-level performance measurements.

The YOLO family has evolved from a relatively simple grid-based detection architecture into a broad collection of highly optimized visual perception models. Its development has introduced important advances in multi-scale prediction, anchor design, feature aggregation, loss functions, training strategies, and end-to-end inference. Understanding these developments provides a foundation for selecting appropriate YOLO architectures, designing application-specific detection pipelines, and evaluating the trade-offs between accuracy, speed, computational efficiency, and deployment reliability.

YOLO 계열(YOLO Family)은 현대 실시간 객체 탐지(Real-Time Object Detection) 분야에서 가장 영향력 있는 발전 중 하나이다. YOLO는 You Only Look Once의 약자로, 입력 이미지를 한 번의 순전파(Forward Pass)로 처리하여 객체 범주와 바운딩 박스 좌표(Bounding Box Coordinates)를 직접 예측하는 통합 탐지 접근 방식을 도입했다. 후보 영역을 먼저 생성한 다음 분류와 위치 추정을 수행하는 기존의 2단계 탐지기(Two-Stage Detector)와 달리, YOLO는 객체 탐지를 통합된 예측 문제로 취급한다. 이러한 설계는 처리 오버헤드를 크게 줄이고 고속 시각 인식(Visual Recognition)을 가능하게 한다.

최초의 YOLO 아키텍처는 영역 기반 객체 탐지 방식의 계산상 한계를 해결하기 위해 개발되었다. R-CNN과 Fast R-CNN과 같은 초기 접근 방식은 추가적인 처리 단계를 발생시키는 영역 제안 알고리즘(Region Proposal Algorithm)에 의존했다. 이러한 방법은 높은 탐지 정확도를 달성했지만, 순차적인 처리 구조로 인해 실시간 성능이 제한되었다. YOLO는 전체 이미지를 신경망의 단일 입력으로 처리할 수 있음을 보여주었으며, 이를 통해 하나의 통합된 계산 과정에서 객체 탐지를 수행할 수 있도록 했다.

YOLO의 기본 원리는 이미지 픽셀을 구조화된 탐지 예측 결과로 직접 매핑하는 것이다. 네트워크는 이미지를 입력받아 바운딩 박스, 클래스 확률(Class Probability), 신뢰도 추정값(Confidence Estimate)의 집합을 생성한다. 각 예측은 이미지 내에 존재할 가능성이 있는 객체를 나타낸다. 분류와 위치 추정이 동시에 수행되므로 기존 2단계 탐지 시스템에서 사용하는 별도의 영역 제안 및 분류 단계를 생략할 수 있다.

최초의 YOLO 방식에서는 입력 이미지가 개념적으로 공간 격자(Spatial Grid)로 나뉜다. 각 격자 셀(Grid Cell)은 중심점이 해당 셀 안에 위치하는 객체를 예측하는 역할을 담당한다. 하나의 셀은 바운딩 박스 예측과 관련 신뢰도 점수, 그리고 클래스 확률을 생성한다. 이러한 출력값을 결합하여 최종 객체 탐지 결과를 생성한다. 현대적인 YOLO 아키텍처는 상당히 발전했지만, 이러한 격자 기반 예측(Grid-Based Prediction) 개념은 통합형 실시간 객체 탐지의 초기 프레임워크를 확립했다.

YOLO의 바운딩 박스 예측은 객체의 중심 좌표, 너비, 높이를 설명하는 기하학적 정보를 포함한다. 신뢰도 점수는 예측된 박스에 객체가 포함되어 있을 가능성을 나타내며, 위치 추정 품질도 반영한다. 클래스 확률은 탐지된 객체가 사전에 정의된 각 범주에 속할 가능성을 나타낸다. 이러한 값을 결합하면 범주별 탐지 신뢰도를 계산할 수 있으며, 추론 과정에서 후보 예측의 순위를 결정하는 데 활용할 수 있다.

최초의 YOLO 아키텍처는 시각적 특징 추출과 객체 예측을 동시에 학습하는 단일 합성곱 신경망(Single Convolutional Network)을 도입했다. 백본(Backbone)은 입력 이미지를 점진적으로 추상화 수준이 높아지는 특징 표현으로 변환했다. 이후 완전 연결 예측 계층(Fully Connected Prediction Layer)이 최종 탐지 출력을 생성했다. 당시에는 계산 효율성이 높은 설계였지만, 이후 버전에서는 특징 표현, 위치 추정 정확도, 확장성을 개선하기 위해 여러 아키텍처 구성 요소가 교체되거나 수정되었다.

YOLO의 중요한 특징 중 하나는 전역적 추론 능력(Global Reasoning Capability)이다. 네트워크가 이미지 전체를 한 번에 처리하기 때문에 탐지 결정을 내릴 때 더 넓은 문맥 정보를 활용할 수 있다. 이를 통해 객체와 시각적으로 유사한 배경 패턴을 구분하고 일부 유형의 오탐(False Positive)을 줄일 수 있다. 그러나 최초의 격자 기반 설계는 작은 객체를 탐지하는 데 어려움을 겪을 수 있었으며, 특히 여러 객체가 동일한 격자 셀에 포함되거나 객체가 매우 밀집된 경우 성능이 저하될 수 있었다.

최초의 YOLO 아키텍처는 위치 추정, 신뢰도, 분류 목적 함수를 결합한 통합 손실 함수(Unified Loss Function)도 도입했다. 위치 추정 손실(Localization Loss)은 예측된 바운딩 박스 좌표와 정답 좌표 사이의 차이를 측정한다. 신뢰도 손실(Confidence Loss)은 예측된 박스에 객체가 포함되어 있는지를 평가하며, 분류 손실(Classification Loss)은 범주 예측의 정확도를 측정한다. 이러한 구성 요소를 함께 최적화함으로써 네트워크는 여러 독립적인 처리 단계가 아닌 하나의 통합된 작업으로 객체 탐지를 학습할 수 있었다.

YOLOv2는 YOLO9000이라고도 불리며, 최초 아키텍처에 몇 가지 중요한 개선 사항을 도입했다. 학습 안정화를 위해 배치 정규화(Batch Normalization)를 채택하고, 더 높은 해상도의 입력 이미지를 사용했으며, 바운딩 박스 예측을 개선하기 위해 앵커 박스(Anchor Box)를 도입했다. 학습 데이터셋에서 대표적인 앵커 형태를 식별하기 위해 차원 군집화(Dimension Clustering)를 적용했다. 이러한 개선을 통해 위치 추정 성능이 향상되었으며, 다양한 크기의 객체를 처리할 수 있게 되었다.

YOLOv2는 탐지 데이터셋과 분류 데이터셋을 결합하는 더욱 유연한 학습 전략도 도입했다. 이를 통해 모델은 바운딩 박스가 주석으로 표시된 데이터에서 탐지 범주를 학습하는 동시에 추가적인 이미지 분류 데이터를 활용할 수 있었다. 그 결과 개발된 YOLO9000 접근 방식은 객체 탐지와 대규모 이미지 분류를 더욱 폭넓은 학습 프레임워크로 통합할 수 있음을 보여주었다. 이러한 발전은 YOLO 기반 시스템이 처리할 수 있는 객체 범주의 범위를 확장했다.

YOLOv3는 Darknet-53을 기반으로 하는 더욱 깊은 특징 추출 아키텍처를 도입했다. 잔차 연결(Residual Connection)은 네트워크 내부의 정보 흐름을 개선하고 더 깊은 백본을 효과적으로 학습할 수 있도록 지원했다. 가장 중요한 아키텍처 기여 중 하나는 다중 스케일 예측(Multi-Scale Prediction)이었다. 하나의 특징 맵에서만 탐지를 수행하는 대신, YOLOv3는 세 가지 서로 다른 공간 해상도에서 예측을 생성하여 작은 객체, 중간 크기 객체, 큰 객체를 탐지하는 능력을 향상시켰다.

YOLOv3의 다중 스케일 예측 메커니즘은 특징 피라미드 개념(Feature Pyramid Concept)을 활용하여 깊은 계층의 의미적 정보와 얕은 계층의 공간적 정보를 결합했다. 고해상도 예측 맵은 작은 객체를 탐지하는 데 특히 유용했으며, 저해상도 예측 맵은 큰 객체를 처리했다. 이를 통해 다양한 크기의 객체에 대한 탐지 성능이 향상되었으며, 이후 YOLO 아키텍처에서도 중요한 설계 원칙으로 자리 잡았다.

YOLOv3는 소프트맥스 기반 분류(Softmax-Based Classification) 전략에만 의존하지 않고 독립적인 로지스틱 분류기(Independent Logistic Classifier)를 사용하여 다중 레이블 범주 예측을 수행했다. 이를 통해 하나의 객체가 여러 의미적 레이블과 연관될 수 있는 상황을 표현할 수 있었다. Darknet-53, 앵커 기반 예측(Anchor-Based Prediction), 다중 스케일 탐지를 결합한 YOLOv3는 실용적인 객체 탐지 시스템을 위한 강력한 기반을 확립했다.

YOLOv4는 백본, 넥, 학습 최적화 기법을 결합하여 추가적인 개선을 도입했다. 아키텍처에는 CSPDarknet53을 백본으로 사용하고, 공간 피라미드 풀링(Spatial Pyramid Pooling)과 경로 집계 구조(Path Aggregation Structure)를 포함했다. 이러한 구성 요소는 특징 추출과 다중 스케일 정보 통합을 개선했다. 또한 YOLOv4는 일반적으로 배거브 프리비즈(Bag of Freebies)와 배거브 스페셜스(Bag of Specials)라고 불리는 다양한 학습 전략을 도입했다.

배거브 프리비즈(Bag of Freebies)는 추론 비용을 증가시키지 않으면서 모델 정확도를 향상시키는 학습 개선 기법을 의미한다. 고급 데이터 증강(Advanced Data Augmentation), 개선된 손실 함수(Improved Loss Function), 최적화된 학습 절차 등이 대표적인 예이다. 배거브 스페셜스(Bag of Specials)는 추가적인 계산 연산을 도입하지만 탐지 품질을 향상시킬 수 있는 아키텍처 변경을 의미한다. YOLOv4는 이러한 전략을 결합하여 정확도와 계산 효율성 사이에서 유리한 균형을 달성했다.

YOLOv5는 접근하기 쉬운 구현, 유연한 모델 스케일링(Model Scaling), 실용적인 배포 생태계로 인해 널리 채택되었다. 일반적으로 나노(Nano), 스몰(Small), 미디엄(Medium), 라지(Large), 엑스트라 라지(Extra-Large)로 구분되는 다양한 용량의 모델을 제공했다. 이러한 구성은 개발자가 추론 속도, 메모리 요구량, 탐지 정확도 사이에서 적절한 균형을 선택할 수 있도록 했다. PyTorch 기반 구현은 학습, 실험, 기존 개발 워크플로와의 통합도 단순화했다.

YOLOv5는 CSP 기반 백본(CSP-Based Backbone), 특징 집계 넥(Feature Aggregation Neck), 앵커 기반 탐지 헤드(Anchor-Based Detection Head)를 포함했다. 여러 입력 이미지 해상도, 자동 앵커 설정(Automatic Anchor Configuration), 다양한 데이터 증강 기법을 지원했다. 학습 파이프라인에는 여러 학습 이미지를 하나의 샘플로 결합하는 모자이크 증강(Mosaic Augmentation)과 같은 기법이 포함되었다. 이를 통해 객체 크기 변화에 대한 강건성이 향상되고 학습 과정에서 더욱 다양한 공간적 배열을 경험할 수 있었다.

YOLOv6는 산업 환경에서의 배포와 추론 효율성에 중점을 두었다. 모델 정확도와 처리 속도 사이의 관계를 개선하기 위해 하드웨어 중심 아키텍처 최적화(Hardware-Oriented Architectural Optimization), 효율적인 합성곱 구조(Efficient Convolutional Structure), 학습 전략을 도입했다. 관련 버전에서는 EfficientRep 백본과 Rep-PAN 넥을 포함했다. 구조적 재매개변수화(Structural Re-Parameterization)를 통해 학습 시 사용되는 일부 연산을 추론 시점에 더 단순한 구조로 결합하여 실행 효율성을 향상시켰다.

YOLOv7은 일반적으로 E-ELAN이라고 불리는 확장 효율적 계층 집계 네트워크(Extended Efficient Layer Aggregation Network)를 비롯하여 아키텍처와 학습 측면의 개선을 도입했다. 설계의 핵심은 효율적인 기울기 전파(Gradient Propagation), 특징 집계(Feature Aggregation), 스케일링 전략(Scaling Strategy)이었다. 또한 YOLOv7은 모델 재매개변수화(Model Re-Parameterization)와 보조 학습 헤드(Auxiliary Training Head)를 활용하여 최적화를 개선했다. 이러한 기술은 실시간 객체 탐지기에 요구되는 실용적인 특성을 유지하면서 높은 성능을 달성하는 데 기여했다.

YOLOv8은 앵커 프리 탐지 헤드(Anchor-Free Detection Head)와 분리형 예측 구조(Decoupled Prediction Structure)를 갖춘 새로운 아키텍처를 도입했다. 이전의 앵커 기반 YOLO 버전과 달리 사전에 정의된 앵커 박스에 의존하지 않고 객체 위치를 예측한다. 탐지 헤드는 분류와 바운딩 박스 회귀를 서로 다른 분기로 분리하여 각 작업이 더욱 특화된 표현을 학습할 수 있도록 한다. 이러한 설계는 앵커 관련 설정 요구 사항을 줄이고 더욱 유연한 탐지 프레임워크를 제공한다.

YOLOv8은 C2f 모듈과 특징 피라미드 개념을 기반으로 수정된 특징 추출 및 집계 구조도 포함했다. 객체 탐지(Object Detection), 인스턴스 세그멘테이션(Instance Segmentation), 이미지 분류(Image Classification), 자세 추정(Pose Estimation) 등 여러 컴퓨터 비전 작업을 지원한다. 이러한 폭넓은 작업 지원은 일관된 소프트웨어 생태계 안에서 여러 시각적 인식 기능이 필요한 응용 분야에 YOLOv8을 유연한 프레임워크로 활용할 수 있도록 한다.

YOLOv9는 프로그래머블 그래디언트 정보(Programmable Gradient Information, PGI)와 일반화된 효율적 계층 집계 네트워크(Generalized Efficient Layer Aggregation Network)를 도입했다. 이러한 개념은 깊은 신경망에서 정보 보존과 기울기 전파를 개선하도록 설계되었다. 아키텍처는 기존 특징 추출 및 네트워크 스케일링 전략에서 발생하는 정보 손실 문제를 해결하고자 했다. 학습 과정에서 유용한 정보의 흐름을 개선함으로써 YOLOv9는 더 큰 모델이나 상당히 많은 계산 자원에만 의존하지 않고 탐지 정확도를 높이는 것을 목표로 했다.

YOLOv10은 학습을 위한 일관된 이중 할당(Consistent Dual Assignments)과 NMS가 필요 없는 추론 전략(NMS-Free Inference Strategy)을 도입하여 추론 오버헤드를 줄이는 데 집중했다. 기존 YOLO 탐지기는 일반적으로 중복 예측을 제거하기 위해 비최대 억제(Non-Maximum Suppression, NMS)에 의존한다. YOLOv10은 아키텍처와 할당 메커니즘을 통해 추론 과정에서 기존 NMS를 사용하지 않고 종단 간 예측(End-to-End Prediction)을 생성하는 방법을 연구했다. 이러한 접근 방식은 후처리 오버헤드를 줄이고 배포 효율성을 향상시킬 수 있다.

YOLO11은 특징 추출, 아키텍처 효율성, 다양한 비전 작업 지원을 개선하면서 YOLO 생태계의 발전을 이어갔다. 일반적으로 배포되는 Ultralytics 구현에서는 C3k2 및 C2PSA 관련 설계 요소를 도입했다. 이러한 구성 요소는 특징 표현과 계산 효율성을 개선하기 위한 것이다. YOLO11은 객체 탐지, 세그멘테이션, 분류, 자세 추정, 방향성 바운딩 박스(Oriented Bounding Box) 작업을 지원하여 다양한 실제 시각 응용 분야를 위한 폭넓은 프레임워크를 제공한다.

보다 최근의 YOLO 개발은 종단 간 탐지, 효율적인 특징 집계, 향상된 위치 추정, 배포 중심 최적화를 계속 연구하고 있다. YOLO라는 이름은 여러 독립적인 연구 및 소프트웨어 프로젝트에서 사용되므로 모델 버전은 정확한 구현, 저장소, 릴리스, 아키텍처를 기준으로 구분해야 한다. 버전 번호만으로 아키텍처가 직접적으로 계승되었음을 확정하거나 서로 다른 구현 사이에서 동일한 학습 및 추론 동작을 보장할 수는 없다.

현대적인 YOLO 모델에서 공통적으로 나타나는 아키텍처 패턴은 백본(Backbone), 넥(Neck), 탐지 헤드(Detection Head)의 결합이다. 백본은 입력 이미지에서 계층적인 시각적 특징을 추출한다. 넥은 서로 다른 공간 해상도의 특징 맵을 결합하여 다양한 크기의 객체에 대한 표현을 개선한다. 탐지 헤드는 이러한 표현을 바운딩 박스와 범주 예측 결과로 변환한다. 세부적인 내부 구조는 세대별로 크게 변화했지만, 이러한 모듈형 구성은 YOLO 계열을 이해하는 데 여전히 유용한 프레임워크이다.

백본은 저수준 에지와 텍스처부터 고수준 의미적 구조에 이르는 시각적 패턴을 학습하는 역할을 담당한다. 초기 YOLO 버전은 비교적 단순한 합성곱 신경망을 사용했지만, 이후 아키텍처에서는 잔차 연결, 교차 단계 부분 연결(Cross-Stage Partial Connection), 효율적인 집계 구조(Efficient Aggregation Structure), 어텐션 관련 구성 요소를 도입했다. 이러한 개선은 파라미터 수, 메모리 사용량, 계산 복잡도를 제어하면서 특징 품질을 높이는 것을 목표로 한다.

넥은 고해상도 특징 맵의 공간적 세부 정보와 깊은 특징 표현의 의미적 정보를 결합하기 위해 다중 스케일 특징 융합(Multi-Scale Feature Fusion)을 수행한다. 특징 피라미드 네트워크와 경로 집계 네트워크(Path Aggregation Network) 개념은 여러 YOLO 아키텍처에 영향을 미쳤다. 하향식 및 상향식 특징 집계를 통해 넥은 다양한 크기의 객체를 인식하는 탐지기의 능력을 향상시킨다. 이는 가까운 위치의 큰 객체와 멀리 떨어진 작은 객체가 함께 존재하는 실제 이미지에서 특히 중요하다.

탐지 헤드는 넥에서 제공하는 특징 맵으로부터 구조화된 예측 결과를 생성한다. YOLO 버전에 따라 앵커 기반 또는 앵커 프리 예측 방식을 사용할 수 있다. 일반적으로 바운딩 박스 좌표, 객체 신뢰도 또는 분류 점수, 범주 확률을 추정한다. 최신 아키텍처에서는 분류와 회귀 분기를 분리하는 구조를 점점 더 많이 사용하며, 이를 통해 의미적 인식과 기하학적 위치 추정을 더욱 독립적으로 최적화할 수 있다.

앵커 기반 YOLO 모델(Anchor-Based YOLO Model)은 가능한 객체의 형태와 크기를 표현하기 위해 사전 정의된 앵커 박스를 사용한다. 학습 과정에서 정답 바운딩 박스는 적절한 앵커와 매칭되며, 네트워크는 이러한 기준 박스에 대한 좌표 조정값을 학습한다. 이 접근 방식은 서로 다른 종횡비를 가진 객체를 예측하기 위한 체계적인 메커니즘을 제공하지만, 적절한 앵커 설정과 타깃 할당 전략이 필요하다. 앵커가 적절하게 선택되지 않으면 학습 효과와 위치 추정 품질이 저하될 수 있다.

앵커 프리 YOLO 모델(Anchor-Free YOLO Model)은 사전 정의된 앵커 박스의 필요성을 제거하고 특징 맵에서 객체의 위치와 크기를 직접 추정한다. 이러한 접근 방식은 모델 설정을 단순화하고 앵커와 관련된 하이퍼파라미터 수를 줄일 수 있다. 또한 객체 분포가 서로 다른 데이터셋에 탐지기를 적용할 때 유연성을 제공한다. 그러나 앵커 프리 탐지에서도 효과적인 양성 샘플 할당(Positive Sample Assignment), 정확한 위치 추정 목적 함수, 밀집된 중첩 객체에 대한 신중한 처리가 여전히 필요하다.

데이터 증강(Data Augmentation)은 YOLO 모델 학습에서 중요한 역할을 수행한다. 무작위 크기 조정(Random Scaling), 이동(Translation), 수평 반전(Horizontal Flipping), 색상 조정(Color Adjustment), 모자이크 증강(Mosaic Augmentation), 믹스업(Mixup)과 같은 기법은 네트워크를 다양한 시각적 조건에 노출시킨다. 이러한 변환은 객체 외형, 크기, 방향, 배경 변화에 대한 강건성을 향상시킨다. 그러나 비현실적인 변환은 학습 데이터와 실제 운영 환경 사이의 불일치를 발생시킬 수 있으므로 목표 응용 분야에 맞게 증강 기법을 선택해야 한다.

모자이크 증강(Mosaic Augmentation)은 여러 YOLO 학습 파이프라인에서 특히 중요한 기법이다. 여러 이미지를 하나의 학습 샘플로 결합하여 서로 다른 크기와 위치에 객체가 포함된 장면을 생성한다. 이를 통해 각 학습 배치 내 객체 배열의 다양성을 높이고 작은 객체의 탐지 성능을 향상시킬 수 있다. 또한 네트워크가 다양한 문맥적 조건에서 객체를 인식하도록 유도한다. 다만 과도한 기하학적 변환은 산업용 데이터셋이나 안전이 중요한 데이터셋의 현실성을 저하시킬 수 있으므로 증강 전략을 신중하게 조정해야 한다.

YOLO 학습은 일반적으로 분류, 위치 추정, 그리고 경우에 따라 객체성(Objectness) 관련 목적 함수를 결합한다. 분류 손실은 예측된 객체 범주의 정확도를 측정한다. 바운딩 박스 회귀 손실은 예측된 박스와 정답 박스 사이의 기하학적 정렬 정도를 평가한다. 아키텍처에 따라 객체성 손실이나 기타 품질 추정 목적 함수가 포함될 수도 있다. 최신 YOLO 구현에서는 바운딩 박스 정확도를 향상시키기 위해 CIoU 또는 관련 방식과 같은 IoU 기반 위치 추정 손실(IoU-Based Localization Loss)을 사용하는 경우가 많다.

위치 추정 손실(Localization Loss)의 선택은 네트워크가 객체의 기하학적 구조를 학습하는 방식에 영향을 미친다. 기존 좌표 기반 회귀 손실(Coordinate-Based Regression Loss)은 예측된 박스 파라미터와 목표 박스 파라미터 사이의 차이를 평가한다. IoU 기반 손실은 예측된 바운딩 박스와 정답 바운딩 박스 사이의 중첩 정도를 직접 고려한다. 고급 손실 함수는 중심점 거리, 종횡비 또는 기타 기하학적 관계를 추가로 반영할 수 있다. 이러한 목적 함수는 수렴을 개선하고 공간적 예측을 위한 더욱 의미 있는 최적화 신호를 제공한다.

YOLO 추론(YOLO Inference)은 일반적으로 전처리(Preprocessing), 신경망 실행(Neural Network Execution), 신뢰도 필터링(Confidence Filtering), 후처리(Post-Processing)로 구성된다. 입력 이미지는 모델이 요구하는 입력 차원에 맞게 크기를 조정하거나 레터박스(Letterbox) 방식으로 변환한다. 이후 네트워크는 하나 이상의 특징 수준에서 후보 탐지 결과를 생성한다. 신뢰도 임계값보다 낮은 예측은 제거되며, 특정 아키텍처가 NMS 없는 추론을 지원하지 않는 경우 중복 탐지 결과는 비최대 억제를 통해 필터링할 수 있다.

신뢰도 임계값(Confidence Threshold)은 탐지기가 객체를 얼마나 엄격하게 보고할 것인지를 결정한다. 일반적으로 높은 임계값은 오탐을 줄이지만 미탐을 증가시킬 수 있다. 낮은 임계값은 재현율(Recall)을 향상시킬 수 있지만 오탐도 증가시킬 수 있다. 적절한 임계값은 운영 요구 사항에 따라 달라진다. 산업 검사에서는 결함 부품을 놓치는 것이 추가 후보를 보고하는 것보다 더 큰 비용을 발생시킬 수 있다. 반면 다른 응용 분야에서는 높은 정밀도와 낮은 오경보율(False Alarm Rate)을 우선시할 수 있다.

합집합 대비 교집합(Intersection over Union, IoU)은 바운딩 박스 위치 추정 품질을 평가하는 데 일반적으로 사용된다. 정밀도(Precision)와 재현율(Recall)은 탐지 성능의 상호 보완적인 측면을 측정하며, 평균 정밀도(Average Precision)는 신뢰도 임계값에 따른 정밀도-재현율 관계를 종합한다. 평균 평균 정밀도(Mean Average Precision, mAP)는 여러 객체 범주에 대한 성능을 집계하며, 여러 IoU 임계값을 평가에 포함할 수 있다. 이러한 지표는 일관된 평가 프로토콜을 통해 서로 다른 YOLO 버전과 구성을 비교할 수 있도록 한다.

YOLO의 성능은 입력 이미지 해상도에 큰 영향을 받는다. 높은 해상도는 더 많은 시각적 세부 정보를 보존하므로 작은 객체의 탐지 성능을 향상시킬 수 있지만, 메모리 요구량과 계산 비용도 증가시킨다. 낮은 해상도는 추론 속도를 높이며 크기가 크고 시각적으로 뚜렷한 객체를 탐지하는 데 충분할 수 있다. 따라서 적절한 이미지 크기를 선택하려면 객체 크기, 카메라 특성, 처리 하드웨어, 허용 가능한 탐지 지연 시간을 함께 고려해야 한다.

모델 스케일링(Model Scaling) 역시 YOLO 계열의 중요한 특성이다. 서로 다른 모델 크기는 네트워크 깊이, 너비, 계산 복잡도 측면에서 다양한 조합을 제공한다. 소형 모델은 일반적으로 계산 자원이 제한된 엣지 장치와 실시간 응용 분야를 위해 설계되며, 대형 모델은 까다로운 탐지 작업을 위한 더 높은 표현 능력을 제공한다. 적절한 모델은 파라미터 수만으로 결정하기보다는 실제 측정과 평가를 통해 선택해야 한다.

하드웨어 가속(Hardware Acceleration)은 실제 운영 환경에 YOLO 모델을 배포하는 데 필수적이다. GPU 기반 추론은 높은 처리량을 제공할 수 있으며, 임베디드 플랫폼에서는 TensorRT, ONNX Runtime 또는 기타 추론 엔진을 통한 특수 최적화가 필요할 수 있다. 양자화(Quantization)와 낮은 수치 정밀도(Reduced Numerical Precision)를 사용하면 효율성을 추가로 향상시킬 수 있지만, 탐지 정확도에 미치는 영향도 측정해야 한다. 배포 성능은 신경망 자체의 이론적인 계산 복잡도뿐만 아니라 전체 처리 파이프라인에 의해 결정된다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 YOLO 모델은 제품 탐지, 부품 위치 추정, 결함 검사, 포장 검증, 자동 분류 등에 폭넓게 활용할 수 있다. 예를 들어 컨베이어 벨트 검사 시스템은 YOLO를 사용하여 개별 제품을 식별하고 바운딩 박스를 찾은 다음 후속 분류 또는 측정을 수행할 수 있다. 탐지기는 독립적인 인식 구성 요소로 작동하거나 추적(Tracking), 분류(Classification), 회귀(Regression)를 통합하는 더 큰 다단계 검사 파이프라인의 일부로 작동할 수 있다.

로봇 시스템에서 YOLO는 내비게이션(Navigation), 장애물 탐지(Obstacle Detection), 조작 계획(Manipulation Planning)을 지원하는 객체 위치 정보를 제공할 수 있다. 그러나 2차원 바운딩 박스는 정확한 3차원 객체 좌표를 직접 제공하지 않는다. 따라서 로봇 응용 분야에서는 YOLO 예측 결과를 깊이 카메라(Depth Camera), 스테레오 비전(Stereo Vision), LiDAR, 기하학적 보정(Geometric Calibration)과 결합할 수 있다. 또한 객체 추적은 연속된 프레임에서 탐지 결과를 연결하여 움직임 추정과 상호작용을 위한 더욱 안정적인 정보를 제공할 수 있다.

자율 이동 로봇(Autonomous Mobile Robot)에서는 탐지 신뢰성을 지연 시간, 시간적 일관성(Temporal Consistency), 환경적 강건성과 함께 고려해야 한다. 높은 벤치마크 정확도를 달성한 모델이라도 추론 시간이 사용 가능한 인식 주기를 초과하면 실제 시스템에 적합하지 않을 수 있다. 모션 블러(Motion Blur), 조명 변화, 가림(Occlusion), 비정상적인 객체 방향도 탐지 신뢰성을 떨어뜨릴 수 있다. 따라서 실제 환경 검증에는 대표적인 운영 조건과 지속적인 시스템 수준의 성능 측정이 포함되어야 한다.

YOLO 계열은 비교적 단순한 격자 기반 탐지 아키텍처에서 고도로 최적화된 다양한 시각적 인식 모델로 발전해 왔다. 이러한 발전 과정에서는 다중 스케일 예측, 앵커 설계, 특징 집계, 손실 함수, 학습 전략, 종단 간 추론 분야에서 중요한 기술적 진보가 이루어졌다. 이러한 발전을 이해하는 것은 적절한 YOLO 아키텍처를 선택하고, 응용 분야에 맞는 객체 탐지 파이프라인을 설계하며, 정확도, 속도, 계산 효율성, 배포 신뢰성 사이의 상충 관계(Trade-Off)를 평가하기 위한 기반을 제공한다.

## 10.05 DETR vs CNN Detectors

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Convolutional neural network-based object detectors and Detection Transformer (DETR) represent two important architectural approaches to modern object detection. CNN-based detectors rely primarily on convolutional operations to extract hierarchical visual features and generate object predictions through specialized detection heads. DETR introduces a transformer-based detection framework that uses attention mechanisms and set prediction to identify objects directly from image representations. Comparing these approaches provides insight into the evolution of object detection from densely generated candidate predictions toward globally coordinated object-level reasoning.

Traditional CNN-based detectors have established the foundation of practical object detection through architectures such as Faster R-CNN, SSD, RetinaNet, and the YOLO family. These models generally use a convolutional backbone to extract visual features, followed by a neck that combines information across different spatial resolutions. A detection head then predicts object categories, bounding box coordinates, and confidence scores. This modular structure provides efficient feature extraction and supports extensive architectural optimization for different deployment environments.

Convolutional operations are particularly effective at identifying local visual patterns. Early layers capture edges, corners, textures, and simple geometric structures, while deeper layers learn increasingly abstract representations of object parts and semantic categories. The hierarchical nature of CNN feature extraction enables efficient processing of image information while preserving important spatial relationships. Feature pyramid structures further extend this capability by combining representations from different backbone stages to support multi-scale object detection.

Most conventional CNN detectors use dense prediction mechanisms that generate numerous candidate detections across spatial locations and feature pyramid levels. Depending on the architecture, these predictions may be associated with predefined anchor boxes or generated through anchor-free localization methods. Classification and bounding box regression are usually performed through separate or partially shared prediction branches. This design provides a structured approach to object recognition and localization but requires carefully designed mechanisms for matching predictions with ground-truth objects during training.

CNN-based detectors commonly rely on Non-Maximum Suppression (NMS) to remove duplicate predictions. Since multiple candidate boxes may correspond to the same physical object, the model produces a collection of overlapping detections. NMS ranks these predictions according to their confidence scores and suppresses boxes with excessive overlap. Although this method is computationally practical and widely adopted, it introduces an additional post-processing stage and requires threshold configuration that can influence the final detection results.

Two-stage CNN detectors such as Faster R-CNN use a region proposal mechanism to identify candidate object regions before performing final classification and localization. One-stage detectors such as SSD, RetinaNet, and YOLO generate predictions directly from feature maps without requiring a separate proposal stage. Both approaches rely on convolutional feature extraction and predefined or learned prediction assignment strategies. Their architectures can achieve high accuracy and inference efficiency, although their training and post-processing procedures may involve several manually configured components.

Detection Transformer, commonly known as DETR, introduced a different formulation of object detection by treating it as a direct set prediction problem. Instead of generating a dense collection of candidate boxes and removing duplicates through conventional NMS, DETR predicts a fixed-size set of object hypotheses. Each prediction represents either an object with a category and bounding box or a special no-object category. This approach provides a unified mechanism for producing object-level predictions without requiring traditional anchor assignment and duplicate suppression.

The original DETR architecture was introduced in 2020 as an end-to-end object detection framework combining convolutional feature extraction with transformer-based reasoning. It demonstrated that object detection could be formulated as a set prediction problem rather than relying on conventional dense detection mechanisms. The architecture consists of a CNN backbone, a transformer encoder, a transformer decoder, and prediction feed-forward networks. These components work together to transform image features into a set of object predictions.

The CNN backbone in DETR extracts spatial feature representations from the input image. A pretrained convolutional network such as ResNet is commonly used to generate a feature map containing semantic information about the visual scene. Unlike conventional CNN detectors, which may directly apply multiple detection heads to different feature pyramid levels, the original DETR architecture generally uses a single backbone feature representation as the input to its transformer processing stage.

The resulting feature map is projected into a fixed-dimensional representation before entering the transformer encoder. Since the transformer architecture does not inherently preserve the spatial arrangement of input features, DETR introduces positional encodings to provide information about the location of each feature within the image. These positional representations allow the attention mechanism to consider spatial relationships when processing image features. Without positional information, the transformer would have difficulty distinguishing different spatial arrangements of otherwise similar visual representations.

The transformer encoder processes the image feature sequence through self-attention and feed-forward operations. Self-attention enables each feature position to interact with information from other positions across the entire image. This provides a mechanism for modeling long-range dependencies and global contextual relationships. In contrast to the predominantly local operations of conventional convolutional layers, attention can directly connect distant image regions and integrate information from different parts of the visual scene.

Global attention is particularly useful when object recognition depends on relationships between distant regions. For example, recognizing an object may require considering its surrounding environment, the relative positions of nearby objects, or broader scene context. CNNs can also capture global information through deep receptive fields and feature aggregation, but transformer attention provides a more direct mechanism for modeling interactions between spatially separated features. This distinction is one of the central architectural differences between DETR and conventional CNN-based detectors.

The transformer decoder receives a set of learned object queries that represent the positions of potential object predictions. These queries are trainable embeddings that interact with encoded image features through cross-attention. Each query attempts to identify an individual object or produce a no-object prediction. Unlike dense CNN detection heads, which generate predictions at many predefined spatial locations, DETR uses a fixed number of object queries to produce a fixed-size prediction set.

Object queries provide a mechanism for assigning separate prediction slots to different objects. During decoder processing, each query gathers relevant information from the encoded image representation and progressively develops an object-specific feature representation. Queries compete and cooperate through attention mechanisms to identify distinct objects within the image. This process allows DETR to generate a set of predictions without relying on conventional anchor boxes or explicit region proposal algorithms.

The number of object queries determines the maximum number of object predictions that the original DETR model can generate for a single image. This number is generally selected to exceed the expected number of objects in the training and deployment datasets. When an image contains fewer objects than the available queries, the remaining predictions are assigned to the no-object category. This fixed-size output representation simplifies the mathematical formulation of the detection problem and supports direct set-based optimization.

A central contribution of DETR is its use of bipartite matching to associate predicted objects with ground-truth annotations. The Hungarian algorithm is used to find an optimal one-to-one assignment between the predicted set and the ground-truth object set. The matching cost considers classification confidence and bounding box similarity. Each ground-truth object is matched with at most one prediction, while unmatched predictions are trained as no-object outputs. This mechanism encourages the model to produce unique object predictions rather than multiple overlapping detections for the same instance.

The bipartite matching procedure is important because it removes the need for conventional anchor-based positive and negative assignment strategies. In dense CNN detectors, thousands of candidate predictions may need to be matched with ground-truth objects according to predefined rules or geometric thresholds. DETR instead performs global assignment between a fixed prediction set and the ground-truth set. This creates a more direct learning objective in which each object is expected to correspond to one distinct prediction.

The original DETR training objective combines classification loss and bounding box regression losses. Classification loss evaluates whether each matched prediction identifies the correct object category or the no-object category. Localization loss measures the geometric accuracy of predicted bounding boxes using L1 distance and Generalized Intersection over Union. These objectives are optimized jointly with the transformer architecture, enabling the model to learn object recognition and localization through end-to-end training.

Generalized Intersection over Union, commonly abbreviated as GIoU, extends conventional Intersection over Union by considering the smallest enclosing box around the predicted and ground-truth boxes. This provides a more informative localization objective when the two boxes do not overlap. Combined with coordinate-based regression loss, GIoU helps the model learn more accurate bounding box predictions. These localization objectives are particularly important because DETR must produce precise object-level outputs through its decoder.

One of the most important advantages of the original DETR architecture is its ability to perform object detection without conventional Non-Maximum Suppression. Since the Hungarian matching objective encourages one-to-one predictions, the model learns to generate a single prediction for each ground-truth object. Duplicate detections are therefore reduced through the learning process rather than being removed through a separate suppression algorithm. This provides a simpler inference pipeline and reduces dependence on manually selected NMS thresholds.

However, the original DETR architecture also introduced several practical challenges. One major limitation was its relatively slow convergence compared with established CNN-based detectors. The transformer decoder needed substantial training to learn effective object queries and spatial relationships. CNN detectors often benefit from carefully designed anchor assignments, multi-scale feature pyramids, and established optimization strategies that allow them to converge more quickly on common detection datasets.

Another limitation of the original DETR was its difficulty in detecting small objects. The original architecture commonly used a relatively low-resolution backbone feature map, which could discard important spatial details during downsampling. Small objects may occupy only a few feature positions and become difficult to distinguish after extensive spatial compression. Although global attention provides strong contextual reasoning, it does not automatically compensate for the loss of fine-grained spatial information.

The original DETR also had substantial computational requirements, particularly in the transformer encoder. Global self-attention computes interactions between feature positions across the image, and its computational complexity increases significantly as the number of spatial positions grows. High-resolution images therefore create additional memory and processing requirements. This limitation motivated research into more efficient attention mechanisms, multi-scale feature representations, and improved transformer architectures.

Deformable DETR was introduced to address important limitations associated with the original architecture. Instead of attending uniformly to all spatial positions, deformable attention focuses on a relatively small set of sampling locations around reference points. This reduces computational complexity and improves the ability to process high-resolution feature representations. Deformable DETR also incorporates multi-scale features, allowing the model to retain spatial information useful for detecting small and medium-sized objects.

Multi-scale deformable attention enables the decoder to gather information from several feature pyramid levels rather than relying on a single low-resolution representation. The model learns where to sample relevant features based on object-related reference points. This improves the integration of local details and global semantic information while reducing the computational burden associated with dense global attention. Deformable DETR therefore provides a more efficient framework for multi-scale object detection.

Subsequent DETR-based architectures have introduced additional improvements in query initialization, matching strategies, training convergence, and inference efficiency. Conditional DETR modifies the attention mechanism to improve the spatial focus of object queries. DAB-DETR introduces dynamic anchor boxes as object queries, providing more explicit geometric information during decoder processing. DN-DETR and DINO introduce denoising-based training strategies that improve the learning of object queries and accelerate convergence.

DINO combines several improvements, including denoising training, improved query selection, and contrastive mechanisms. These techniques help the transformer decoder learn more effective object representations and improve detection performance. Such developments demonstrate that DETR is not a single fixed architecture but a broader design philosophy that can incorporate different mechanisms for improving object-level prediction, training efficiency, and localization accuracy.

RT-DETR extends the DETR approach toward real-time object detection. It introduces an efficient hybrid encoder and a carefully designed decoder that reduces computational requirements while maintaining end-to-end prediction. Its architecture uses multi-scale features and efficient attention processing to improve the balance between accuracy and latency. RT-DETR demonstrates that transformer-based detection can be adapted for practical applications where real-time processing is an essential requirement.

The differences between CNN-based detectors and DETR are particularly visible in their prediction mechanisms. Conventional CNN detectors often generate dense predictions across feature map locations and subsequently filter them using NMS. DETR generates a fixed set of object predictions through object queries and uses bipartite matching during training to establish one-to-one object assignments. This changes the detection problem from dense candidate evaluation toward direct object-set prediction.

Their feature extraction strategies also differ. CNN-based detectors primarily rely on convolutional operations and hierarchical feature aggregation. DETR combines CNN feature extraction with transformer attention, allowing the model to establish global relationships between spatially separated image regions. However, these approaches are not mutually exclusive. Modern DETR variants continue to use convolutional backbones and multi-scale feature representations, while modern CNN detectors increasingly incorporate attention mechanisms and global contextual processing.

Training complexity represents another important difference. CNN-based detectors frequently depend on anchor configurations, matching thresholds, positive-negative sampling strategies, and NMS parameters. DETR simplifies several of these components through object queries and Hungarian matching. Nevertheless, DETR requires careful configuration of transformer dimensions, query counts, learning schedules, and matching costs. Its training process can also demand substantial computational resources, particularly for large-scale datasets and high-resolution inputs.

Inference behavior differs as well. Traditional CNN detectors generally require confidence filtering and NMS, although some modern architectures support end-to-end NMS-free prediction. Original DETR avoids conventional NMS because duplicate suppression is incorporated into its set-based learning formulation. However, the absence of NMS does not automatically guarantee lower inference latency. Transformer operations, decoder complexity, and feature resolution can still influence the total processing time.

Detection accuracy should be evaluated using consistent metrics when comparing CNN detectors and DETR-based architectures. Mean Average Precision provides a standardized measure of classification and localization performance across object categories. Precision, recall, and Average Precision at different IoU thresholds reveal additional characteristics of detection quality. Computational measurements such as parameter count, floating-point operations, GPU memory consumption, and inference latency are equally important when evaluating deployment suitability.

For small-object detection, the quality of multi-scale feature representations is particularly important. CNN detectors such as RetinaNet and modern YOLO variants often use feature pyramid structures to preserve high-resolution spatial information. The original DETR architecture was comparatively weak in this area because of its limited feature resolution. Deformable DETR and subsequent multi-scale transformer architectures improved this capability by integrating features from different spatial resolutions.

For crowded scenes, both architectural approaches face challenges involving overlapping objects, occlusion, and visually similar categories. CNN-based detectors may generate several overlapping predictions that require careful NMS configuration. DETR uses one-to-one matching to encourage distinct object predictions, but its performance still depends on effective query representation and sufficient model capacity. Neither approach completely eliminates the difficulty of distinguishing heavily overlapping instances.

In industrial computer vision, CNN-based detectors remain attractive because of their mature implementation ecosystem, high inference efficiency, and extensive optimization support. Applications such as conveyor belt inspection, component identification, packaging verification, and defect localization often require predictable processing latency and stable deployment. YOLO and other CNN-based detectors can provide effective solutions when the object categories and operating conditions are relatively well defined.

DETR-based architectures may provide advantages in industrial scenes where global context, complex object relationships, and flexible object-level reasoning are important. For example, identifying multiple interacting components or interpreting densely arranged objects may benefit from attention-based feature interactions. However, these advantages should be validated against the actual dataset and hardware platform. The complexity of transformer inference may not always justify replacing an optimized CNN detector in a resource-constrained inspection system.

In robotics and Physical AI systems, the choice between CNN-based detectors and DETR-based architectures should consider the broader perception pipeline. Object detection may serve as an input to tracking, depth estimation, motion planning, obstacle avoidance, and robotic manipulation. A detector must therefore provide not only accurate bounding boxes but also sufficiently low latency and stable predictions across consecutive frames. In some applications, combining CNN-based detection with transformer-based scene understanding may provide a practical architectural compromise.

Real-time deployment introduces additional engineering requirements for both approaches. CNN detectors can often be optimized through TensorRT, ONNX Runtime, quantization, and hardware-specific convolution acceleration. Transformer-based detectors may require additional optimization for attention operations, memory access, and decoder execution. The actual performance depends on the target GPU, embedded accelerator, input resolution, batch size, numerical precision, and software implementation.

The evolution from CNN-based detection toward DETR-based architectures represents a broader transition in visual recognition. CNN detectors established efficient hierarchical feature extraction and dense object prediction as practical foundations for real-time perception. DETR introduced global attention, object queries, bipartite matching, and direct set prediction as an alternative formulation. Subsequent developments have combined these principles with multi-scale processing and efficient attention mechanisms to address earlier limitations.

CNN-based detectors and DETR should therefore be understood as complementary architectural approaches rather than mutually exclusive technologies. CNN architectures remain highly effective when computational efficiency, mature deployment tools, and predictable real-time behavior are primary requirements. DETR-based architectures offer a different perspective on object-level representation, global contextual reasoning, and end-to-end set prediction. Understanding their respective strengths, limitations, and design principles provides a foundation for selecting and developing object detection systems for modern computer vision, robotics, and Physical AI applications.

합성곱 신경망 기반 객체 탐지기(Convolutional Neural Network-Based Object Detector)와 디텍션 트랜스포머(Detection Transformer, DETR)는 현대 객체 탐지(Object Detection) 분야에서 중요한 두 가지 아키텍처 접근 방식이다. CNN 기반 탐지기는 주로 합성곱 연산(Convolution Operation)을 사용하여 계층적인 시각적 특징을 추출하고, 특화된 탐지 헤드(Detection Head)를 통해 객체 예측을 생성한다. DETR은 어텐션 메커니즘(Attention Mechanism)과 집합 예측(Set Prediction)을 사용하는 트랜스포머 기반 탐지 프레임워크를 도입하여 이미지 표현으로부터 객체를 식별한다. 이러한 접근 방식을 비교하면 객체 탐지가 밀집된 후보 예측에서 전역적으로 조정된 객체 수준 추론으로 발전해 온 과정을 이해할 수 있다.

Faster R-CNN, SSD, RetinaNet, YOLO 계열과 같은 기존 CNN 기반 탐지기는 실용적인 객체 탐지의 기반을 확립했다. 이러한 모델은 일반적으로 합성곱 백본(Convolutional Backbone)을 사용하여 시각적 특징을 추출하고, 이후 넥(Neck)을 통해 서로 다른 공간 해상도의 정보를 결합한다. 탐지 헤드는 객체 범주, 바운딩 박스 좌표(Bounding Box Coordinates), 신뢰도 점수(Confidence Score)를 예측한다. 이러한 모듈형 구조는 효율적인 특징 추출을 제공하며 다양한 배포 환경에 맞춰 광범위한 아키텍처 최적화를 지원한다.

합성곱 연산은 국소적인 시각 패턴을 식별하는 데 특히 효과적이다. 초기 계층은 에지(Edge), 모서리(Corner), 텍스처(Texture), 단순한 기하학적 구조를 포착하며, 깊은 계층은 객체의 부분과 의미적 범주에 대한 점점 더 추상적인 표현을 학습한다. CNN 특징 추출의 계층적 특성은 중요한 공간적 관계를 보존하면서 이미지 정보를 효율적으로 처리할 수 있도록 한다. 특징 피라미드 구조(Feature Pyramid Structure)는 서로 다른 백본 단계의 표현을 결합하여 다중 스케일 객체 탐지(Multi-Scale Object Detection)를 지원함으로써 이러한 능력을 더욱 확장한다.

대부분의 기존 CNN 탐지기는 공간적 위치와 특징 피라미드 수준 전반에서 다수의 후보 탐지 결과를 생성하는 밀집 예측 메커니즘(Dense Prediction Mechanism)을 사용한다. 아키텍처에 따라 이러한 예측은 사전 정의된 앵커 박스(Anchor Box)와 연결되거나 앵커 프리(Anchor-Free) 위치 추정 방법으로 생성될 수 있다. 분류와 바운딩 박스 회귀(Bounding Box Regression)는 일반적으로 별도의 예측 분기 또는 일부 계층을 공유하는 분기를 통해 수행된다. 이러한 설계는 객체 인식과 위치 추정을 위한 체계적인 접근 방식을 제공하지만, 학습 과정에서 예측 결과와 정답 객체를 매칭하기 위한 신중한 메커니즘이 필요하다.

CNN 기반 탐지기는 일반적으로 중복 예측을 제거하기 위해 비최대 억제(Non-Maximum Suppression, NMS)에 의존한다. 여러 후보 박스가 동일한 실제 객체를 나타낼 수 있으므로 모델은 서로 중첩되는 탐지 결과를 생성한다. NMS는 신뢰도 점수에 따라 예측 결과의 순위를 정하고 중첩도가 지나치게 높은 박스를 억제한다. 이 방법은 계산 측면에서 실용적이며 널리 사용되지만, 추가적인 후처리 단계(Post-Processing Stage)를 발생시키고 최종 탐지 결과에 영향을 미칠 수 있는 임계값 설정을 요구한다.

Faster R-CNN과 같은 2단계 CNN 탐지기(Two-Stage CNN Detector)는 최종 분류와 위치 추정을 수행하기 전에 영역 제안 메커니즘(Region Proposal Mechanism)을 사용하여 후보 객체 영역을 식별한다. SSD, RetinaNet, YOLO와 같은 1단계 탐지기(One-Stage Detector)는 별도의 제안 단계를 거치지 않고 특징 맵에서 직접 예측을 생성한다. 두 접근 방식 모두 합성곱 특징 추출과 사전 정의되거나 학습 가능한 예측 할당 전략에 의존한다. 이러한 아키텍처는 높은 정확도와 추론 효율성을 달성할 수 있지만, 학습과 후처리 과정에는 여러 수동 설정 요소가 포함될 수 있다.

일반적으로 DETR이라고 불리는 디텍션 트랜스포머(Detection Transformer)는 객체 탐지를 직접적인 집합 예측 문제(Direct Set Prediction Problem)로 취급함으로써 다른 방식의 접근을 도입했다. 밀집된 후보 박스를 생성한 후 기존 NMS로 중복을 제거하는 대신, DETR은 고정된 크기의 객체 가설 집합을 예측한다. 각 예측은 범주와 바운딩 박스를 가진 객체이거나 특별한 비객체 범주(No-Object Category)를 나타낸다. 이러한 접근 방식은 기존의 앵커 할당과 중복 억제 없이 객체 수준 예측을 생성하는 통합 메커니즘을 제공한다.

최초의 DETR 아키텍처는 2020년에 CNN 기반 특징 추출과 트랜스포머 기반 추론을 결합한 종단 간 객체 탐지 프레임워크(End-to-End Object Detection Framework)로 소개되었다. 이 아키텍처는 기존의 밀집 탐지 메커니즘에 의존하지 않고 객체 탐지를 집합 예측 문제로 정식화할 수 있음을 보여주었다. 아키텍처는 CNN 백본, 트랜스포머 인코더(Transformer Encoder), 트랜스포머 디코더(Transformer Decoder), 예측 피드포워드 네트워크(Prediction Feed-Forward Network)로 구성된다. 이러한 구성 요소는 함께 작동하여 이미지 특징을 객체 예측 집합으로 변환한다.

DETR의 CNN 백본은 입력 이미지로부터 공간적 특징 표현(Spatial Feature Representation)을 추출한다. 일반적으로 ResNet과 같은 사전 학습된 합성곱 네트워크를 사용하여 시각적 장면의 의미적 정보를 포함하는 특징 맵을 생성한다. 여러 특징 피라미드 수준에 탐지 헤드를 직접 적용하는 기존 CNN 탐지기와 달리, 최초의 DETR 아키텍처는 일반적으로 하나의 백본 특징 표현을 트랜스포머 처리 단계의 입력으로 사용한다.

생성된 특징 맵은 트랜스포머 인코더에 입력되기 전에 고정된 차원의 표현으로 투영(Projection)된다. 트랜스포머 아키텍처는 입력 특징의 공간적 배열을 본질적으로 보존하지 않으므로, DETR은 각 특징의 이미지 내 위치 정보를 제공하기 위해 위치 인코딩(Positional Encoding)을 도입한다. 이러한 위치 표현을 통해 어텐션 메커니즘은 이미지 특징을 처리할 때 공간적 관계를 고려할 수 있다. 위치 정보가 없다면 트랜스포머는 시각적으로 유사한 표현이라도 서로 다른 공간적 배열을 구분하는 데 어려움을 겪을 수 있다.

트랜스포머 인코더는 셀프 어텐션(Self-Attention)과 피드포워드 연산을 통해 이미지 특징 시퀀스를 처리한다. 셀프 어텐션은 각 특징 위치가 전체 이미지의 다른 위치에 있는 정보와 상호작용할 수 있도록 한다. 이를 통해 장거리 의존성(Long-Range Dependency)과 전역적인 문맥 관계(Global Contextual Relationship)를 모델링할 수 있다. 주로 국소적인 연산을 수행하는 기존 합성곱 계층과 달리, 어텐션은 이미지에서 멀리 떨어진 영역을 직접 연결하고 시각적 장면의 서로 다른 부분에 있는 정보를 통합할 수 있다.

전역 어텐션(Global Attention)은 객체 인식이 서로 멀리 떨어진 영역 사이의 관계에 의존할 때 특히 유용하다. 예를 들어 객체를 인식하려면 주변 환경, 인접 객체의 상대적 위치, 더 넓은 장면의 문맥을 고려해야 할 수 있다. CNN도 깊은 수용 영역(Receptive Field)과 특징 집계를 통해 전역 정보를 포착할 수 있지만, 트랜스포머 어텐션은 공간적으로 분리된 특징 사이의 상호작용을 더욱 직접적으로 모델링하는 메커니즘을 제공한다. 이러한 차이는 DETR과 기존 CNN 기반 탐지기를 구분하는 핵심적인 아키텍처 차이 중 하나이다.

트랜스포머 디코더는 잠재적인 객체 예측 위치를 나타내는 학습된 객체 쿼리(Object Query) 집합을 입력받는다. 이러한 쿼리는 인코딩된 이미지 특징과 교차 어텐션(Cross-Attention)을 통해 상호작용하는 학습 가능한 임베딩(Embedding)이다. 각 쿼리는 개별 객체를 식별하거나 비객체 예측을 생성하려고 시도한다. 공간적 위치가 사전에 정의된 다수의 탐지 결과를 생성하는 밀집 CNN 탐지 헤드와 달리, DETR은 고정된 수의 객체 쿼리를 사용하여 고정 크기의 예측 집합을 생성한다.

객체 쿼리는 서로 다른 객체에 별도의 예측 슬롯(Prediction Slot)을 할당하는 메커니즘을 제공한다. 디코더 처리 과정에서 각 쿼리는 인코딩된 이미지 표현으로부터 관련 정보를 수집하고 점진적으로 객체별 특징 표현을 형성한다. 쿼리는 어텐션 메커니즘을 통해 상호 경쟁하고 협력하면서 이미지 내의 서로 다른 객체를 식별한다. 이러한 과정은 DETR이 기존 앵커 박스나 명시적인 영역 제안 알고리즘에 의존하지 않고 객체 예측 집합을 생성할 수 있도록 한다.

객체 쿼리의 수는 최초의 DETR 모델이 하나의 이미지에서 생성할 수 있는 최대 객체 예측 수를 결정한다. 일반적으로 이 수는 학습 및 배포 데이터셋에서 예상되는 객체 수보다 많도록 설정한다. 이미지에 포함된 객체 수가 사용 가능한 쿼리보다 적으면 나머지 예측은 비객체 범주(No-Object Category)로 할당된다. 이러한 고정 크기 출력 표현은 객체 탐지 문제의 수학적 정식화를 단순화하고 직접적인 집합 기반 최적화(Set-Based Optimization)를 지원한다.

DETR의 핵심적인 기여 중 하나는 예측된 객체와 정답 주석(Ground-Truth Annotation)을 연결하기 위해 이분 매칭(Bipartite Matching)을 사용한다는 점이다. 헝가리안 알고리즘(Hungarian Algorithm)은 예측 집합과 정답 객체 집합 사이에서 최적의 일대일 할당(One-to-One Assignment)을 찾는 데 사용된다. 매칭 비용(Matching Cost)은 분류 신뢰도와 바운딩 박스 유사도를 고려한다. 각 정답 객체는 최대 하나의 예측과 매칭되며, 매칭되지 않은 예측은 비객체 출력으로 학습된다. 이러한 메커니즘은 동일한 객체에 대해 여러 개의 중첩된 탐지 결과를 생성하는 대신 고유한 객체 예측을 생성하도록 모델을 유도한다.

이분 매칭 절차는 기존 앵커 기반 양성 및 음성 할당 전략이 필요하지 않다는 점에서 중요하다. 밀집 CNN 탐지기에서는 수천 개의 후보 예측을 사전 정의된 규칙이나 기하학적 임계값에 따라 정답 객체와 매칭해야 할 수 있다. 반면 DETR은 고정된 예측 집합과 정답 집합 사이에서 전역적인 할당을 수행한다. 이를 통해 각 객체가 하나의 고유한 예측에 대응해야 하는 더욱 직접적인 학습 목적 함수를 구성한다.

최초의 DETR 학습 목적 함수는 분류 손실(Classification Loss)과 바운딩 박스 회귀 손실(Bounding Box Regression Loss)을 결합한다. 분류 손실은 매칭된 예측이 올바른 객체 범주 또는 비객체 범주를 식별하는지 평가한다. 위치 추정 손실(Localization Loss)은 L1 거리와 일반화된 합집합 대비 교집합(Generalized Intersection over Union, GIoU)을 사용하여 예측된 바운딩 박스의 기하학적 정확도를 측정한다. 이러한 목적 함수는 트랜스포머 아키텍처와 함께 공동으로 최적화되며, 모델이 종단 간 학습을 통해 객체 인식과 위치 추정을 학습할 수 있도록 한다.

일반적으로 GIoU라고 불리는 일반화된 합집합 대비 교집합(Generalized Intersection over Union)은 예측 박스와 정답 박스를 둘러싸는 가장 작은 박스를 고려함으로써 기존 IoU를 확장한 개념이다. 이를 통해 두 박스가 서로 중첩되지 않는 경우에도 더욱 유용한 위치 추정 목적 함수를 제공한다. 좌표 기반 회귀 손실과 결합하면 GIoU는 모델이 더욱 정확한 바운딩 박스 예측을 학습하도록 돕는다. 이러한 위치 추정 목적 함수는 DETR이 디코더를 통해 정밀한 객체 수준 출력을 생성해야 한다는 점에서 특히 중요하다.

최초의 DETR 아키텍처가 가진 가장 중요한 장점 중 하나는 기존의 비최대 억제 없이 객체 탐지를 수행할 수 있다는 점이다. 헝가리안 매칭 목적 함수는 일대일 예측을 유도하기 때문에 모델은 각 정답 객체에 대해 하나의 예측을 생성하도록 학습한다. 따라서 중복 탐지는 별도의 억제 알고리즘을 통해 제거하는 것이 아니라 학습 과정에서 감소한다. 이를 통해 추론 파이프라인을 단순화하고 수동으로 설정하는 NMS 임계값에 대한 의존성을 줄일 수 있다.

그러나 최초의 DETR 아키텍처는 몇 가지 실질적인 문제도 가지고 있었다. 주요 한계 중 하나는 기존 CNN 기반 탐지기와 비교했을 때 수렴 속도가 상대적으로 느리다는 점이었다. 트랜스포머 디코더가 효과적인 객체 쿼리와 공간적 관계를 학습하려면 상당한 학습 과정이 필요했다. CNN 탐지기는 일반적으로 신중하게 설계된 앵커 할당, 다중 스케일 특징 피라미드, 검증된 최적화 전략의 이점을 얻기 때문에 일반적인 객체 탐지 데이터셋에서 더 빠르게 수렴할 수 있다.

최초의 DETR이 가진 또 다른 한계는 작은 객체를 탐지하는 데 어려움이 있다는 점이었다. 최초의 아키텍처는 일반적으로 비교적 낮은 해상도의 백본 특징 맵을 사용했으며, 다운샘플링 과정에서 중요한 공간적 세부 정보가 손실될 수 있었다. 작은 객체는 소수의 특징 위치만 차지할 수 있으며, 공간적 압축이 크게 진행된 이후에는 구별하기 어려워진다. 전역 어텐션이 강력한 문맥 추론을 제공하더라도 세밀한 공간 정보의 손실을 자동으로 보완하지는 못한다.

최초의 DETR은 특히 트랜스포머 인코더에서 상당한 계산 요구량을 발생시키기도 했다. 전역 셀프 어텐션은 이미지의 모든 특징 위치 사이의 상호작용을 계산하며, 공간적 위치의 수가 증가할수록 계산 복잡도가 크게 증가한다. 따라서 고해상도 이미지는 추가적인 메모리와 처리 자원을 요구한다. 이러한 한계는 더욱 효율적인 어텐션 메커니즘, 다중 스케일 특징 표현, 개선된 트랜스포머 아키텍처에 관한 연구를 촉진했다.

디포머블 DETR(Deformable DETR)은 최초 아키텍처의 중요한 한계를 해결하기 위해 도입되었다. 모든 공간적 위치에 균일하게 어텐션을 적용하는 대신, 기준점(Reference Point) 주변의 비교적 적은 수의 샘플링 위치에 집중하는 디포머블 어텐션(Deformable Attention)을 사용한다. 이를 통해 계산 복잡도를 줄이고 고해상도 특징 표현을 더욱 효과적으로 처리할 수 있다. 디포머블 DETR은 다중 스케일 특징도 통합하여 작은 객체와 중간 크기 객체를 탐지하는 데 유용한 공간 정보를 보존한다.

다중 스케일 디포머블 어텐션(Multi-Scale Deformable Attention)은 단일 저해상도 표현에 의존하는 대신 여러 특징 피라미드 수준에서 정보를 수집할 수 있도록 한다. 모델은 객체와 관련된 기준점을 기반으로 관련 특징을 어디에서 샘플링할지 학습한다. 이를 통해 국소적인 세부 정보와 전역적인 의미 정보를 통합하면서 밀집된 전역 어텐션에 따른 계산 부담을 줄인다. 따라서 디포머블 DETR은 다중 스케일 객체 탐지를 위한 더욱 효율적인 프레임워크를 제공한다.

이후의 DETR 기반 아키텍처는 쿼리 초기화(Query Initialization), 매칭 전략(Matching Strategy), 학습 수렴, 추론 효율성을 개선하기 위한 추가적인 기술을 도입했다. 컨디셔널 DETR(Conditional DETR)은 객체 쿼리의 공간적 집중도를 향상시키기 위해 어텐션 메커니즘을 수정했다. DAB-DETR은 동적 앵커 박스(Dynamic Anchor Box)를 객체 쿼리로 도입하여 디코더 처리 과정에서 더욱 명시적인 기하학적 정보를 제공한다. DN-DETR과 DINO는 객체 쿼리 학습을 개선하고 수렴 속도를 높이는 노이즈 제거 기반 학습 전략(Denoising-Based Training Strategy)을 도입했다.

DINO는 노이즈 제거 학습(Denoising Training), 개선된 쿼리 선택(Query Selection), 대조 메커니즘(Contrastive Mechanism) 등 여러 개선 사항을 결합한다. 이러한 기술은 트랜스포머 디코더가 더욱 효과적인 객체 표현을 학습하도록 돕고 탐지 성능을 향상시킨다. 이러한 발전은 DETR이 하나의 고정된 아키텍처가 아니라 객체 수준 예측, 학습 효율성, 위치 추정 정확도를 개선하기 위한 다양한 메커니즘을 포함할 수 있는 폭넓은 설계 철학임을 보여준다.

RT-DETR은 실시간 객체 탐지(Real-Time Object Detection)를 위해 DETR 접근 방식을 확장한 아키텍처이다. 효율적인 하이브리드 인코더(Hybrid Encoder)와 신중하게 설계된 디코더를 도입하여 종단 간 예측을 유지하면서 계산 요구량을 줄인다. 이 아키텍처는 다중 스케일 특징과 효율적인 어텐션 처리를 사용하여 정확도와 지연 시간 사이의 균형을 개선한다. RT-DETR은 실시간 처리가 필수적인 실제 응용 분야에 트랜스포머 기반 탐지를 적용할 수 있음을 보여준다.

CNN 기반 탐지기와 DETR의 차이는 특히 예측 메커니즘에서 명확하게 나타난다. 기존 CNN 탐지기는 일반적으로 특징 맵의 공간적 위치 전반에서 밀집 예측을 생성한 다음 NMS를 사용하여 필터링한다. DETR은 객체 쿼리를 통해 고정된 객체 예측 집합을 생성하며, 학습 과정에서는 이분 매칭을 사용하여 일대일 객체 할당을 수행한다. 이러한 방식은 객체 탐지 문제를 밀집된 후보 평가에서 직접적인 객체 집합 예측으로 변화시킨다.

특징 추출 전략에서도 차이가 나타난다. CNN 기반 탐지기는 주로 합성곱 연산과 계층적 특징 집계에 의존한다. DETR은 CNN 특징 추출과 트랜스포머 어텐션을 결합하여 이미지에서 공간적으로 분리된 영역 사이의 전역적인 관계를 형성할 수 있도록 한다. 그러나 이러한 접근 방식은 서로 배타적인 것은 아니다. 최신 DETR 변형 모델도 합성곱 백본과 다중 스케일 특징 표현을 계속 사용하며, 현대적인 CNN 탐지기도 점점 더 어텐션 메커니즘과 전역 문맥 처리를 통합하고 있다.

학습 복잡도(Training Complexity)도 중요한 차이점이다. CNN 기반 탐지기는 앵커 설정, 매칭 임계값, 양성 및 음성 샘플링 전략, NMS 파라미터에 의존하는 경우가 많다. DETR은 객체 쿼리와 헝가리안 매칭을 통해 이러한 구성 요소 중 일부를 단순화한다. 그러나 DETR 역시 트랜스포머 차원, 쿼리 수, 학습률 스케줄, 매칭 비용에 대한 신중한 설정이 필요하다. 또한 대규모 데이터셋과 고해상도 입력을 처리할 때는 상당한 계산 자원이 요구될 수 있다.

추론 동작(Inference Behavior)에도 차이가 있다. 기존 CNN 탐지기는 일반적으로 신뢰도 필터링과 NMS를 필요로 하지만, 일부 최신 아키텍처는 종단 간 NMS 없는 예측을 지원한다. 최초의 DETR은 집합 기반 학습 방식에 중복 억제 기능이 포함되어 있기 때문에 기존 NMS를 사용하지 않는다. 그러나 NMS가 없다는 사실만으로 추론 지연 시간이 더 짧아지는 것은 아니다. 트랜스포머 연산, 디코더 복잡도, 특징 해상도도 전체 처리 시간에 영향을 미칠 수 있다.

CNN 탐지기와 DETR 기반 아키텍처를 비교할 때는 일관된 지표를 사용하여 탐지 정확도를 평가해야 한다. 평균 평균 정밀도(Mean Average Precision, mAP)는 객체 범주 전반의 분류 및 위치 추정 성능을 표준화하여 측정한다. 정밀도(Precision), 재현율(Recall), 서로 다른 IoU 임계값에서의 평균 정밀도(Average Precision)는 탐지 품질의 추가적인 특성을 보여준다. 파라미터 수, 부동소수점 연산량(Floating-Point Operations), GPU 메모리 사용량, 추론 지연 시간과 같은 계산 측정 지표도 배포 적합성을 평가할 때 동일하게 중요하다.

작은 객체 탐지(Small Object Detection)에서는 다중 스케일 특징 표현의 품질이 특히 중요하다. RetinaNet과 최신 YOLO 변형 모델과 같은 CNN 탐지기는 작은 객체의 공간 정보를 보존하기 위해 특징 피라미드 구조를 사용하는 경우가 많다. 최초의 DETR은 제한된 특징 해상도 때문에 이 영역에서 상대적으로 약한 성능을 보였다. 디포머블 DETR과 이후의 다중 스케일 트랜스포머 아키텍처는 서로 다른 공간 해상도의 특징을 통합함으로써 이러한 능력을 개선했다.

혼잡한 장면(Crowded Scene)에서는 두 아키텍처 모두 객체 중첩, 가림(Occlusion), 시각적으로 유사한 범주와 관련된 문제에 직면한다. CNN 기반 탐지기는 여러 개의 중첩된 예측을 생성할 수 있으므로 신중한 NMS 설정이 필요할 수 있다. DETR은 일대일 매칭을 통해 서로 구별되는 객체 예측을 유도하지만, 성능은 여전히 효과적인 쿼리 표현과 충분한 모델 용량에 의존한다. 어느 접근 방식도 심하게 중첩된 객체 인스턴스를 구분하는 어려움을 완전히 제거하지는 못한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서는 성숙한 구현 생태계, 높은 추론 효율성, 폭넓은 최적화 지원으로 인해 CNN 기반 탐지기가 여전히 매력적이다. 컨베이어 벨트 검사, 부품 식별, 포장 검증, 결함 위치 추정과 같은 응용 분야는 예측 가능한 처리 지연 시간과 안정적인 배포를 요구하는 경우가 많다. YOLO 및 기타 CNN 기반 탐지기는 객체 범주와 운영 조건이 비교적 명확하게 정의된 경우 효과적인 해결책을 제공할 수 있다.

DETR 기반 아키텍처는 전역 문맥, 복잡한 객체 관계, 유연한 객체 수준 추론이 중요한 산업 환경에서 이점을 제공할 수 있다. 예를 들어 여러 상호작용 부품을 식별하거나 밀집된 배열의 객체를 해석하는 작업은 어텐션 기반 특징 상호작용의 이점을 얻을 수 있다. 그러나 이러한 장점은 실제 데이터셋과 하드웨어 플랫폼을 기준으로 검증해야 한다. 트랜스포머 추론의 복잡성은 자원이 제한된 검사 시스템에서 최적화된 CNN 탐지기를 대체할 만큼 충분한 이점을 제공하지 못할 수도 있다.

로보틱스와 Physical AI 시스템에서는 CNN 기반 탐지기와 DETR 기반 탐지기 중 하나를 선택할 때 더 넓은 인식 파이프라인을 고려해야 한다. 객체 탐지는 추적(Tracking), 깊이 추정(Depth Estimation), 운동 계획(Motion Planning), 장애물 회피(Obstacle Avoidance), 로봇 조작(Robotic Manipulation)을 위한 입력으로 활용될 수 있다. 따라서 탐지기는 정확한 바운딩 박스뿐만 아니라 충분히 낮은 지연 시간과 연속된 프레임에서 안정적인 예측을 제공해야 한다. 일부 응용 분야에서는 CNN 기반 탐지와 트랜스포머 기반 장면 이해(Scene Understanding)를 결합하는 방식이 실용적인 아키텍처 절충안이 될 수 있다.

실시간 배포(Real-Time Deployment)는 두 접근 방식 모두에 추가적인 엔지니어링 요구 사항을 발생시킨다. CNN 탐지기는 TensorRT, ONNX Runtime, 양자화(Quantization), 하드웨어 특화 합성곱 가속을 통해 최적화할 수 있는 경우가 많다. 트랜스포머 기반 탐지기는 어텐션 연산, 메모리 접근, 디코더 실행에 대한 추가적인 최적화가 필요할 수 있다. 실제 성능은 대상 GPU, 임베디드 가속기(Embedded Accelerator), 입력 해상도, 배치 크기, 수치 정밀도, 소프트웨어 구현에 따라 달라진다.

CNN 기반 탐지기에서 DETR 기반 아키텍처로의 발전은 시각 인식(Visual Recognition)의 더 광범위한 전환을 나타낸다. CNN 탐지기는 효율적인 계층적 특징 추출과 밀집 객체 예측을 실시간 인식의 실용적인 기반으로 확립했다. DETR은 전역 어텐션, 객체 쿼리, 이분 매칭, 직접적인 집합 예측을 대안적인 문제 정식화 방식으로 도입했다. 이후의 발전은 초기 한계를 해결하기 위해 이러한 원리를 다중 스케일 처리 및 효율적인 어텐션 메커니즘과 결합해 왔다.

따라서 CNN 기반 탐지기와 DETR은 상호 배타적인 기술이 아니라 상호 보완적인 아키텍처 접근 방식으로 이해해야 한다. CNN 아키텍처는 계산 효율성, 성숙한 배포 도구, 예측 가능한 실시간 동작이 주요 요구 사항일 때 여전히 매우 효과적이다. DETR 기반 아키텍처는 객체 수준 표현, 전역 문맥 추론, 종단 간 집합 예측에 대해 다른 관점을 제공한다. 두 접근 방식의 강점과 한계, 설계 원리를 이해하는 것은 현대 컴퓨터 비전, 로보틱스, Physical AI 응용 분야를 위한 객체 탐지 시스템을 선택하고 개발하는 데 필요한 기반을 제공한다.

## 10.06 Detection Metrics mAP IoU [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Object detection evaluation requires more than determining whether a model correctly identifies an object category. A reliable detection system must also estimate the object\'s spatial location and dimensions with sufficient accuracy. Unlike image classification, where evaluation primarily focuses on category prediction, object detection evaluates both semantic recognition and geometric localization. Intersection over Union (IoU), Precision, Recall, Average Precision (AP), and mean Average Precision (mAP) are fundamental metrics used to measure these complementary aspects of detection performance.

The evaluation process begins by comparing predicted bounding boxes with ground-truth annotations. A ground-truth bounding box represents the manually annotated location of an object, while a predicted bounding box represents the model\'s estimated location. Each prediction includes a category label and a confidence score. Evaluation determines whether the predicted category is correct and whether its spatial overlap with the corresponding ground-truth object satisfies the required localization threshold.

Intersection over Union is one of the most important geometric metrics in object detection. IoU measures the overlap between a predicted bounding box and a ground-truth bounding box relative to their combined area. It is calculated by dividing the area of intersection by the area of union. The resulting value ranges from zero to one, where zero indicates no overlap and one indicates perfect alignment between the two boxes.

Mathematically, IoU can be expressed as the ratio between the intersection area and the union area of two bounding boxes. The intersection represents the region shared by the predicted and ground-truth boxes. The union represents the total area covered by both boxes without counting their overlapping region twice. This formulation provides a normalized measure that can be applied consistently to objects with different dimensions and positions.

IoU is particularly useful because it evaluates localization quality independently of the absolute object size. A small object and a large object can both achieve the same IoU value when their relative spatial alignment is equivalent. This makes IoU suitable for comparing bounding box accuracy across different object categories and image resolutions. However, IoU alone does not evaluate whether the predicted category is semantically correct.

The interpretation of IoU depends on the threshold selected for evaluation. A threshold of 0.50 means that a predicted bounding box must overlap at least half of the ground-truth object\'s area according to the IoU calculation to qualify as a sufficiently localized detection. A threshold of 0.75 imposes a stricter localization requirement. Higher thresholds demand more precise bounding box alignment and can reveal localization weaknesses that may not be apparent under more permissive evaluation conditions.

Different IoU thresholds provide different perspectives on detection performance. At IoU 0.50, a detector may receive credit for identifying an object even when its bounding box is not perfectly aligned. At IoU 0.75, the same prediction may be considered incorrect because its spatial accuracy is insufficient. Evaluating multiple thresholds therefore helps distinguish models that recognize objects reliably from models that also achieve precise localization.

IoU is also important when determining whether a predicted detection is a true positive or false positive. A prediction is generally considered a true positive when its category matches the ground-truth category, its IoU satisfies the evaluation threshold, and the corresponding ground-truth object has not already been assigned to another prediction. If any of these conditions is not satisfied, the prediction may be classified as a false positive. The exact matching rules depend on the evaluation protocol.

Ground-truth matching normally follows a one-to-one assignment principle within each object category. When multiple predictions overlap the same ground-truth object, only the highest-ranked eligible prediction is counted as a true positive. Additional predictions for that object are treated as false positives. This rule prevents a detector from artificially increasing its performance by generating numerous overlapping bounding boxes around a single object.

Precision measures the proportion of predicted positive detections that are actually correct. It is calculated by dividing the number of true positives by the total number of predicted positive detections, which includes both true positives and false positives. High precision indicates that the detector produces relatively few incorrect detections. This metric is especially important in applications where false alarms create operational costs or require unnecessary human intervention.

Recall measures the proportion of actual ground-truth objects that the detector successfully identifies. It is calculated by dividing the number of true positives by the total number of ground-truth positive objects. High recall indicates that the detector successfully finds most objects present in the image. Recall is particularly important in applications where missing an object may create significant safety, quality, or operational consequences.

Precision and recall describe different aspects of detection quality. A detector can achieve high precision by reporting only predictions with very high confidence, but this may cause it to miss many objects and reduce recall. Conversely, a detector can increase recall by accepting lower-confidence predictions, but this may introduce more false positives and reduce precision. Evaluating both metrics is therefore necessary to understand the practical behavior of an object detection model.

The confidence threshold determines which predictions are retained during evaluation or deployment. Each detection produced by a model is associated with a confidence score representing its estimated reliability. Predictions below a selected threshold are discarded, while predictions above the threshold are retained. Increasing the threshold generally improves precision but may reduce recall. Decreasing the threshold generally improves recall but may increase false positive detections.

The relationship between precision and recall is commonly represented using a Precision-Recall curve. This curve is generated by varying the confidence threshold and calculating the corresponding precision and recall values. Each point represents a different operating condition of the detector. The resulting curve provides a comprehensive view of how detection performance changes as the model becomes more or less selective in reporting candidate objects.

A Precision-Recall curve is particularly useful because a single precision or recall value cannot fully describe model performance. Two detectors may achieve similar precision at one confidence threshold while behaving very differently at other thresholds. One model may maintain high precision over a broad recall range, while another may experience a rapid increase in false positives as recall increases. The curve reveals these differences and supports more informed model comparisons.

Average Precision summarizes the Precision-Recall relationship into a single numerical value. AP is calculated as the area under the Precision-Recall curve or through an interpolation-based approximation defined by the evaluation protocol. A higher AP indicates that the detector maintains stronger precision across different recall levels. Because AP considers predictions over multiple confidence thresholds, it provides a more comprehensive measure than precision or recall calculated at one fixed operating point.

Different evaluation implementations may use different methods to calculate Average Precision. Some approaches integrate the complete Precision-Recall curve, while others apply interpolation at predefined recall levels. The historical PASCAL VOC evaluation protocol introduced an eleven-point interpolation method, while later VOC evaluations and COCO use more detailed precision-recall sampling approaches. Consequently, AP values should always be interpreted in the context of the benchmark and evaluation implementation used.

Mean Average Precision extends Average Precision across multiple object categories. For each category, the evaluation process calculates an individual AP value. These category-specific AP values are then averaged to produce mAP. This provides a summary of detection performance across the complete set of evaluated categories rather than focusing on only one object class. It is one of the most widely reported metrics in object detection research and practical model benchmarking.

The calculation of mAP requires consistent evaluation procedures across all categories. Each category is evaluated independently using its own ground-truth objects and predicted detections. Predictions are ranked according to confidence scores, matched against ground-truth objects, and classified as true positives or false positives. The resulting Precision-Recall curve is used to calculate AP for that category. The final mAP value is obtained by averaging the AP values of all evaluated categories.

In a dataset containing ten object categories, for example, each category produces its own AP value. The arithmetic mean of these ten values becomes the overall mAP. This averaging process prevents categories with many annotations from automatically dominating the metric. However, it also means that a category with relatively few examples can influence the overall result as much as a category containing thousands of objects. Therefore, per-class AP values should be examined alongside the overall mAP.

One important distinction in object detection evaluation is the difference between mAP at a single IoU threshold and mAP across multiple IoU thresholds. The metric commonly written as mAP\\@0.50 calculates AP using an IoU threshold of 0.50. This provides a relatively permissive evaluation of localization quality. The metric mAP\\@0.75 uses a stricter threshold and places greater emphasis on accurate bounding box positioning.

The COCO evaluation protocol introduced a more comprehensive metric commonly known as mAP\\@0.50:0.95. It evaluates AP at ten IoU thresholds ranging from 0.50 to 0.95 in increments of 0.05. The AP values calculated at these thresholds are averaged to produce the final metric. This approach evaluates both object recognition and increasingly precise localization, providing a more demanding assessment than evaluation at IoU 0.50 alone.

mAP\\@0.50 and mAP\\@0.50:0.95 can produce noticeably different results for the same detector. A model may achieve high mAP\\@0.50 because it identifies most objects with reasonably overlapping bounding boxes. However, its performance may decrease substantially at higher IoU thresholds if its localization predictions are imprecise. This difference provides valuable information about whether a model needs improvements in semantic recognition, bounding box regression, or both.

The COCO evaluation framework also reports additional metrics that provide more detailed insights into detection performance. AP for small, medium, and large objects helps identify whether a detector performs consistently across object sizes. These categories are defined according to the annotated object area in the evaluation dataset. Such measurements are particularly useful when a model performs well on large objects but struggles with small or distant objects.

Average Recall is another metric used in object detection evaluation. AR measures the proportion of ground-truth objects that can be successfully recovered under specified evaluation conditions and a defined maximum number of detections. Unlike AP, which considers the precision-recall relationship, AR focuses more directly on the detector\'s ability to identify available objects. It can help reveal whether the model fails to generate sufficient candidate detections.

Object detection benchmarks also distinguish between category-specific performance and overall detection performance. A detector may achieve excellent results for visually distinctive categories while performing poorly on objects with similar appearances. Per-class AP analysis helps identify these weaknesses. Confusion matrices can provide additional information about category misclassification, although object detection confusion matrices require careful handling of unmatched predictions and missed ground-truth objects.

False positives and false negatives have different operational implications. A false positive occurs when the model reports an object that does not satisfy the evaluation requirements. This may result from background patterns, reflections, partial objects, or incorrect classification. A false negative occurs when a real object is not detected. It may be caused by occlusion, insufficient image resolution, motion blur, poor illumination, or weak feature representation. Understanding the sources of these errors is essential for improving detection systems.

Localization errors should also be distinguished from classification errors. A classification error occurs when a detected region is assigned an incorrect category. A localization error occurs when the predicted category may be correct, but the bounding box does not sufficiently overlap the ground-truth region. Some predictions may contain both types of errors. Separating these failure modes helps determine whether improvements should focus on feature extraction, classification learning, bounding box regression, or data annotation quality.

Non-Maximum Suppression can influence evaluation results because it determines which overlapping predictions remain before matching. A high NMS IoU threshold allows more overlapping predictions to survive, potentially increasing duplicate detections. A low NMS threshold suppresses more boxes, but it may also remove valid detections of closely positioned objects. Therefore, NMS configuration should be selected carefully, especially in crowded scenes and applications involving multiple adjacent components.

The maximum number of detections per image is another evaluation parameter that can influence AP and AR. If the limit is too low, valid objects may be removed before evaluation, particularly in crowded scenes. If the limit is sufficiently high, the detector can retain more candidate objects, although this may also increase computational and post-processing requirements. Benchmark protocols such as COCO define specific maximum detection settings to ensure consistent comparisons.

Detection evaluation also depends heavily on the quality of ground-truth annotations. Incorrect bounding box coordinates, missing objects, inconsistent category labels, and ambiguous object boundaries can distort evaluation results. A model may correctly identify an object but receive a false positive classification because the annotation is incomplete or inaccurate. Reliable evaluation therefore requires carefully reviewed annotation data and consistent labeling rules across the dataset.

Dataset composition influences the interpretation of mAP. A dataset containing mostly large, clearly visible objects may produce higher scores than a dataset containing small, occluded, or densely arranged objects. Differences in illumination, camera angle, object appearance, background complexity, and class distribution can also affect results. Meaningful model comparisons require identical test datasets and consistent annotation and evaluation procedures.

For industrial computer vision, evaluation should reflect the actual inspection requirements rather than relying exclusively on general-purpose benchmark metrics. In a conveyor belt inspection system, detecting every product may be more important than achieving extremely precise bounding box alignment. In contrast, robotic manipulation may require accurate localization because object position directly affects grasp planning. The relative importance of precision, recall, and IoU thresholds should therefore be determined by the operational task.

Consider an industrial system that detects products moving along a conveyor belt. If a missed product causes an incorrect counting result or disrupts downstream sorting, recall becomes a critical metric. If false detections trigger unnecessary robotic actions, precision also becomes important. When the detected bounding boxes are used to estimate object dimensions or determine manipulation regions, stricter IoU requirements may be necessary. The evaluation protocol should reflect these actual system-level consequences.

In robotic perception and Physical AI systems, detection metrics should also be considered alongside temporal stability and tracking performance. A detector may achieve high frame-level mAP but produce unstable bounding boxes across consecutive video frames. Such instability can affect object tracking, motion estimation, obstacle avoidance, and manipulation planning. Evaluating detection quality together with tracking metrics and temporal consistency provides a more realistic assessment of system performance.

Inference speed and computational efficiency are not directly represented by mAP or IoU, but they are essential engineering considerations. Two detectors may achieve similar mAP while having significantly different inference latency, GPU memory requirements, and processing throughput. Real-time applications must evaluate both detection quality and execution performance. Measurements should include the complete processing pipeline, including image preprocessing, model inference, confidence filtering, NMS, and result communication.

A reproducible object detection evaluation process requires consistent dataset partitioning, model configuration, confidence handling, and metric implementation. Training, validation, and test datasets should be separated appropriately to avoid information leakage. Hyperparameters should be selected using validation data, while final performance should be reported on an independent test set. The same image resolution, preprocessing procedures, and evaluation software should be used when comparing different models.

The distinction between validation metrics and test metrics is particularly important. Validation mAP is used during development to select model configurations, monitor convergence, and identify overfitting. Test mAP provides an independent estimate of generalization performance after model development is complete. Repeatedly optimizing decisions against the test set can introduce evaluation bias and produce overly optimistic performance estimates. A reliable benchmark therefore preserves the test set for final assessment.

In addition to reporting aggregate metrics, a comprehensive evaluation report should include per-class AP, mAP at multiple IoU thresholds, precision, recall, and representative failure cases. Detection results should also be analyzed by object size, image conditions, and relevant operating scenarios. This combination of numerical measurements and qualitative error analysis helps explain why a model performs well or poorly and identifies specific opportunities for improvement.

The interpretation of detection metrics should always consider the limitations of each measurement. A high mAP value does not necessarily guarantee that a model is suitable for a particular industrial or robotic application. It may perform poorly under unusual lighting, extreme occlusion, unexpected object orientations, or real-time processing constraints. Similarly, a model with slightly lower mAP may provide better operational value if it offers higher recall, lower latency, or more stable predictions under actual deployment conditions.

IoU, Precision, Recall, AP, and mAP form the fundamental evaluation framework for modern object detection. IoU measures geometric overlap, precision measures the reliability of positive predictions, and recall measures the proportion of actual objects successfully detected. Average Precision summarizes the precision-recall relationship for an individual category, while mean Average Precision aggregates these results across multiple categories. Together with multi-threshold evaluation, object-size analysis, and computational measurements, these metrics provide a comprehensive foundation for evaluating, comparing, and improving object detection systems.

객체 탐지 평가(Object Detection Evaluation)는 모델이 객체 범주를 올바르게 식별하는지만 판단하는 작업이 아니다. 신뢰할 수 있는 탐지 시스템은 객체의 공간적 위치와 크기도 충분히 정확하게 추정해야 한다. 주로 범주 예측에 초점을 맞추는 이미지 분류(Image Classification)와 달리, 객체 탐지는 의미적 인식(Semantic Recognition)과 기하학적 위치 추정(Geometric Localization)을 모두 평가한다. 합집합 대비 교집합(Intersection over Union, IoU), 정밀도(Precision), 재현율(Recall), 평균 정밀도(Average Precision, AP), 평균 평균 정밀도(Mean Average Precision, mAP)는 이러한 상호 보완적인 탐지 성능을 측정하는 기본 지표이다.

평가 과정은 예측된 바운딩 박스(Predicted Bounding Box)를 정답 주석(Ground-Truth Annotation)과 비교하는 것에서 시작한다. 정답 바운딩 박스는 사람이 주석으로 표시한 객체의 위치를 나타내며, 예측 바운딩 박스는 모델이 추정한 위치를 나타낸다. 각 예측에는 범주 레이블(Category Label)과 신뢰도 점수(Confidence Score)가 포함된다. 평가는 예측된 범주가 올바른지, 그리고 해당 객체와의 공간적 중첩도가 요구되는 위치 추정 임계값(Localization Threshold)을 만족하는지를 판단한다.

합집합 대비 교집합(IoU)은 객체 탐지에서 가장 중요한 기하학적 지표 중 하나이다. IoU는 예측된 바운딩 박스와 정답 바운딩 박스 사이의 중첩 영역을 두 박스의 전체 결합 영역과 비교하여 측정한다. 교집합 영역(Intersection Area)을 합집합 영역(Union Area)으로 나누어 계산한다. 결과값은 0에서 1 사이의 범위를 가지며, 0은 중첩이 전혀 없음을 의미하고 1은 두 박스가 완벽하게 일치함을 의미한다.

수학적으로 IoU는 두 바운딩 박스의 교집합 면적을 합집합 면적으로 나눈 비율로 표현할 수 있다. 교집합은 예측 박스와 정답 박스가 공유하는 영역을 나타낸다. 합집합은 중첩 영역을 두 번 계산하지 않고 두 박스가 차지하는 전체 면적을 나타낸다. 이러한 정규화된 측정 방식은 크기와 위치가 서로 다른 객체에도 일관되게 적용할 수 있다.

IoU는 객체의 절대적인 크기와 관계없이 위치 추정 품질을 평가할 수 있다는 점에서 특히 유용하다. 작은 객체와 큰 객체도 상대적인 공간 정렬 상태가 동일하다면 같은 IoU 값을 얻을 수 있다. 따라서 IoU는 서로 다른 객체 범주와 이미지 해상도에서 바운딩 박스 정확도를 비교하는 데 적합하다. 그러나 IoU만으로는 예측된 객체 범주가 의미적으로 올바른지를 평가할 수 없다.

IoU의 해석은 평가에 사용되는 임계값에 따라 달라진다. IoU 임계값 0.50은 예측된 바운딩 박스가 정답 객체 영역과 최소 50% 이상의 중첩도를 가져야 충분히 정확한 위치 추정 결과로 인정된다는 의미이다. IoU 임계값 0.75는 더욱 엄격한 위치 추정 조건을 적용한다. 임계값이 높을수록 바운딩 박스의 정렬 정확도에 대한 요구 사항이 높아지며, 상대적으로 관대한 평가 조건에서는 드러나지 않을 수 있는 위치 추정의 약점을 확인할 수 있다.

서로 다른 IoU 임계값은 탐지 성능에 대한 다양한 관점을 제공한다. IoU 0.50에서는 바운딩 박스가 완벽하게 정렬되지 않았더라도 객체를 식별하면 탐지 성공으로 인정될 수 있다. 반면 IoU 0.75에서는 동일한 예측이 공간적 정확도 부족으로 인해 잘못된 탐지로 평가될 수 있다. 따라서 여러 임계값을 평가하면 객체를 안정적으로 인식하는 모델과 정밀한 위치 추정까지 수행하는 모델을 구분할 수 있다.

IoU는 예측된 탐지 결과가 진양성(True Positive) 또는 위양성(False Positive)인지 결정할 때도 중요하다. 일반적으로 예측된 범주가 정답 범주와 일치하고, IoU가 평가 임계값을 만족하며, 해당 정답 객체가 다른 예측에 이미 할당되지 않았다면 진양성으로 판단한다. 이러한 조건 중 하나라도 만족하지 못하면 위양성으로 분류될 수 있다. 구체적인 매칭 규칙은 평가 프로토콜(Evaluation Protocol)에 따라 달라질 수 있다.

정답 객체 매칭(Ground-Truth Matching)은 일반적으로 각 객체 범주 내에서 일대일 할당(One-to-One Assignment) 원칙을 따른다. 여러 예측이 동일한 정답 객체와 중첩되는 경우, 가장 높은 순위를 가진 적격 예측 하나만 진양성으로 계산한다. 동일한 객체에 대한 추가 예측은 위양성으로 처리한다. 이러한 규칙은 하나의 객체 주변에 여러 개의 중첩된 바운딩 박스를 생성하여 모델의 성능을 인위적으로 높이는 것을 방지한다.

정밀도(Precision)는 모델이 긍정적인 탐지 결과로 예측한 항목 중 실제로 올바른 탐지 결과가 차지하는 비율을 측정한다. 진양성 수를 진양성과 위양성을 모두 포함하는 전체 긍정 예측 수로 나누어 계산한다. 정밀도가 높다는 것은 탐지기가 상대적으로 적은 수의 잘못된 탐지 결과를 생성한다는 의미이다. 이 지표는 오탐이 운영 비용을 발생시키거나 불필요한 사람의 개입을 요구하는 응용 분야에서 특히 중요하다.

재현율(Recall)은 실제 정답 객체 중 탐지기가 성공적으로 식별한 객체의 비율을 측정한다. 진양성 수를 전체 정답 객체 수로 나누어 계산한다. 재현율이 높다는 것은 이미지에 존재하는 대부분의 객체를 탐지기가 성공적으로 찾아낸다는 의미이다. 객체를 놓치는 것이 안전, 품질 또는 운영 측면에서 심각한 결과를 초래할 수 있는 응용 분야에서는 재현율이 특히 중요하다.

정밀도와 재현율은 탐지 품질의 서로 다른 측면을 설명한다. 탐지기는 매우 높은 신뢰도를 가진 예측만 보고함으로써 높은 정밀도를 달성할 수 있지만, 이 경우 많은 객체를 놓쳐 재현율이 감소할 수 있다. 반대로 낮은 신뢰도의 예측까지 허용하면 재현율을 높일 수 있지만, 위양성이 증가하여 정밀도가 낮아질 수 있다. 따라서 객체 탐지 모델의 실제 동작을 이해하려면 두 지표를 모두 평가해야 한다.

신뢰도 임계값(Confidence Threshold)은 평가 또는 배포 과정에서 어떤 예측을 유지할 것인지를 결정한다. 모델이 생성하는 각 탐지 결과에는 해당 예측의 신뢰성을 나타내는 신뢰도 점수가 부여된다. 선택한 임계값보다 낮은 예측은 제거되고, 임계값보다 높은 예측은 유지된다. 일반적으로 임계값을 높이면 정밀도가 향상되지만 재현율은 감소할 수 있다. 임계값을 낮추면 재현율이 향상되는 대신 위양성 탐지가 증가할 수 있다.

정밀도와 재현율 사이의 관계는 일반적으로 정밀도-재현율 곡선(Precision-Recall Curve)으로 표현한다. 이 곡선은 신뢰도 임계값을 변화시키면서 그에 따른 정밀도와 재현율을 계산하여 생성한다. 각 점은 탐지기의 서로 다른 동작 조건을 나타낸다. 이렇게 생성된 곡선은 탐지기가 후보 객체를 보고하는 기준을 더 엄격하게 또는 더 완화할 때 탐지 성능이 어떻게 변화하는지 종합적으로 보여준다.

정밀도-재현율 곡선은 단일 정밀도 또는 재현율 값만으로는 모델의 전체 성능을 설명할 수 없기 때문에 특히 유용하다. 두 탐지기가 하나의 신뢰도 임계값에서 유사한 정밀도를 달성하더라도 다른 임계값에서는 전혀 다른 성능을 보일 수 있다. 한 모델은 넓은 재현율 범위에서 높은 정밀도를 유지할 수 있지만, 다른 모델은 재현율이 증가할수록 위양성이 급격히 증가할 수 있다. 이 곡선은 이러한 차이를 보여주며 더욱 정확한 모델 비교를 지원한다.

평균 정밀도(Average Precision, AP)는 정밀도-재현율 관계를 하나의 수치로 요약한다. AP는 정밀도-재현율 곡선 아래의 면적을 계산하거나 평가 프로토콜에서 정의한 보간 방식(Interpolation-Based Approximation)을 사용하여 계산한다. AP가 높다는 것은 다양한 재현율 수준에서 탐지기가 더 높은 정밀도를 유지한다는 의미이다. AP는 여러 신뢰도 임계값에 걸친 예측을 고려하므로 하나의 고정된 동작 지점에서 계산한 정밀도 또는 재현율보다 더욱 포괄적인 측정값을 제공한다.

평균 정밀도를 계산하는 방법은 평가 구현에 따라 다를 수 있다. 일부 방식은 전체 정밀도-재현율 곡선을 적분하며, 다른 방식은 사전에 정의된 재현율 지점에서 보간을 적용한다. 역사적으로 PASCAL VOC 평가 프로토콜은 11개 지점 보간 방식(Eleven-Point Interpolation)을 도입했으며, 이후의 VOC 평가와 COCO는 더욱 세밀한 정밀도-재현율 샘플링 방식을 사용한다. 따라서 AP 값은 항상 사용된 벤치마크와 평가 구현의 맥락에서 해석해야 한다.

평균 평균 정밀도(Mean Average Precision, mAP)는 여러 객체 범주에 대한 평균 정밀도를 확장한 지표이다. 각 범주에 대해 개별 AP 값을 계산한 다음, 범주별 AP 값을 평균하여 mAP를 산출한다. 이를 통해 하나의 객체 클래스에만 집중하지 않고 전체 평가 범주에 걸친 탐지 성능을 요약할 수 있다. mAP는 객체 탐지 연구와 실제 모델 벤치마킹에서 가장 널리 보고되는 지표 중 하나이다.

mAP를 계산하려면 모든 범주에 걸쳐 일관된 평가 절차가 필요하다. 각 범주는 자체적인 정답 객체와 예측 탐지 결과를 사용하여 독립적으로 평가된다. 예측은 신뢰도 점수에 따라 순위가 정해지고, 정답 객체와 매칭된 다음 진양성 또는 위양성으로 분류된다. 이렇게 생성된 정밀도-재현율 곡선을 사용하여 해당 범주의 AP를 계산한다. 최종 mAP 값은 평가 대상 전체 범주의 AP 값을 평균하여 산출한다.

예를 들어 10개의 객체 범주를 포함하는 데이터셋에서는 각 범주별로 개별 AP 값이 생성된다. 이 10개 값의 산술평균이 전체 mAP가 된다. 이러한 평균화 과정은 주석 수가 많은 범주가 자동으로 전체 지표를 지배하는 것을 방지한다. 그러나 상대적으로 적은 예제를 가진 범주도 수천 개의 객체를 포함하는 범주와 동일한 비중으로 전체 결과에 영향을 미칠 수 있다. 따라서 전체 mAP와 함께 클래스별 AP 값도 검토해야 한다.

객체 탐지 평가에서 중요한 차이점 중 하나는 단일 IoU 임계값에서 계산한 mAP와 여러 IoU 임계값에서 계산한 mAP의 차이이다. 일반적으로 mAP\\@0.50으로 표기하는 지표는 IoU 임계값 0.50을 사용하여 AP를 계산한다. 이는 위치 추정 품질을 비교적 관대하게 평가하는 방식이다. mAP\\@0.75는 더욱 엄격한 임계값을 사용하며 바운딩 박스 위치의 정확도에 더 큰 비중을 둔다.

COCO 평가 프로토콜은 mAP\\@0.50:0.95로 널리 알려진 더욱 포괄적인 지표를 도입했다. 이 지표는 0.50부터 0.95까지 0.05 간격으로 증가하는 10개의 IoU 임계값에서 AP를 평가한다. 각 임계값에서 계산한 AP 값을 평균하여 최종 지표를 생성한다. 이러한 접근 방식은 객체 인식과 점점 더 정밀해지는 위치 추정을 함께 평가하므로 IoU 0.50만 사용하는 평가보다 더욱 엄격한 성능 측정을 제공한다.

mAP\\@0.50과 mAP\\@0.50:0.95는 동일한 탐지기에 대해서도 눈에 띄게 다른 결과를 생성할 수 있다. 모델이 적절한 수준으로 중첩되는 바운딩 박스를 통해 대부분의 객체를 식별한다면 mAP\\@0.50은 높게 나타날 수 있다. 그러나 위치 추정 결과가 정밀하지 않으면 높은 IoU 임계값에서 성능이 크게 감소할 수 있다. 이러한 차이는 모델이 의미적 인식, 바운딩 박스 회귀 또는 두 가지 모두를 개선해야 하는지를 판단하는 데 유용한 정보를 제공한다.

COCO 평가 프레임워크는 탐지 성능을 더욱 세밀하게 이해할 수 있도록 추가적인 지표도 보고한다. 작은 객체, 중간 크기 객체, 큰 객체에 대한 AP는 탐지기가 객체 크기에 따라 일관된 성능을 보이는지를 파악하는 데 도움이 된다. 이러한 범주는 평가 데이터셋에서 주석으로 표시된 객체 면적을 기준으로 정의된다. 이러한 측정은 큰 객체에서는 우수한 성능을 보이지만 작은 객체나 멀리 떨어진 객체에서는 어려움을 겪는 모델을 분석할 때 특히 유용하다.

평균 재현율(Average Recall, AR)은 객체 탐지 평가에 사용되는 또 다른 지표이다. AR은 지정된 평가 조건과 이미지당 최대 탐지 수 제한에서 정답 객체 중 성공적으로 탐지할 수 있는 비율을 측정한다. 정밀도-재현율 관계를 고려하는 AP와 달리 AR은 탐지기가 존재하는 객체를 찾아내는 능력에 더욱 직접적으로 초점을 맞춘다. 이 지표는 모델이 충분한 수의 후보 탐지 결과를 생성하지 못하는 문제를 파악하는 데 도움이 될 수 있다.

객체 탐지 벤치마크는 범주별 성능과 전체 탐지 성능도 구분한다. 탐지기는 시각적으로 뚜렷한 범주에서 우수한 결과를 달성하면서도 외형이 유사한 객체에서는 낮은 성능을 보일 수 있다. 클래스별 AP 분석은 이러한 약점을 식별하는 데 도움이 된다. 혼동 행렬(Confusion Matrix)은 범주 오분류에 대한 추가 정보를 제공할 수 있지만, 객체 탐지의 혼동 행렬은 매칭되지 않은 예측과 누락된 정답 객체를 신중하게 처리해야 한다.

위양성과 위음성(False Negative)은 운영 측면에서 서로 다른 영향을 미친다. 위양성은 모델이 평가 요구 사항을 만족하지 못하는 객체를 탐지 결과로 보고하는 경우 발생한다. 배경 패턴, 반사, 부분적으로 보이는 객체, 잘못된 분류 등이 원인이 될 수 있다. 위음성은 실제 객체가 탐지되지 않는 경우 발생한다. 가림(Occlusion), 부족한 이미지 해상도, 모션 블러(Motion Blur), 불량한 조명, 약한 특징 표현 등이 원인이 될 수 있다. 이러한 오류의 원인을 이해하는 것은 탐지 시스템을 개선하는 데 필수적이다.

위치 추정 오류(Localization Error)는 분류 오류(Classification Error)와도 구분해야 한다. 분류 오류는 탐지된 영역에 잘못된 범주가 할당되는 경우를 의미한다. 위치 추정 오류는 예측된 범주가 올바를 수 있지만 바운딩 박스가 정답 영역과 충분히 중첩되지 않는 경우를 의미한다. 일부 예측에서는 두 가지 오류가 동시에 발생할 수 있다. 이러한 실패 유형을 구분하면 특징 추출, 분류 학습, 바운딩 박스 회귀 또는 데이터 주석 품질 중 어느 부분을 개선해야 하는지 판단하는 데 도움이 된다.

비최대 억제(NMS)는 매칭 전에 어떤 중첩 예측을 유지할 것인지 결정하므로 평가 결과에 영향을 미칠 수 있다. 높은 NMS IoU 임계값은 더 많은 중첩 예측이 유지되도록 하여 중복 탐지를 증가시킬 수 있다. 낮은 NMS 임계값은 더 많은 박스를 억제하지만 서로 가까이 위치한 객체의 유효한 탐지 결과까지 제거할 수 있다. 따라서 혼잡한 장면과 서로 인접한 여러 부품을 처리하는 응용 분야에서는 NMS 설정을 신중하게 선택해야 한다.

이미지당 최대 탐지 수(Maximum Number of Detections per Image)도 AP와 AR에 영향을 미칠 수 있는 평가 파라미터이다. 이 제한이 지나치게 낮으면 특히 혼잡한 장면에서 유효한 객체가 평가 전에 제거될 수 있다. 반대로 제한을 충분히 높게 설정하면 탐지기가 더 많은 후보 객체를 유지할 수 있지만, 계산 비용과 후처리 요구량이 증가할 수 있다. COCO와 같은 벤치마크 프로토콜은 일관된 비교를 위해 특정 최대 탐지 설정을 정의한다.

객체 탐지 평가는 정답 주석의 품질에도 크게 의존한다. 잘못된 바운딩 박스 좌표, 누락된 객체, 일관되지 않은 범주 레이블, 모호한 객체 경계는 평가 결과를 왜곡할 수 있다. 모델이 객체를 올바르게 식별하더라도 주석이 불완전하거나 부정확하면 위양성으로 평가될 수 있다. 따라서 신뢰할 수 있는 평가를 위해서는 신중하게 검토된 주석 데이터와 데이터셋 전반에 걸쳐 일관된 레이블링 규칙이 필요하다.

데이터셋 구성은 mAP의 해석에도 영향을 미친다. 대부분 크고 명확하게 보이는 객체로 구성된 데이터셋은 작거나 가려져 있거나 밀집된 객체를 포함하는 데이터셋보다 높은 점수를 생성할 수 있다. 조명, 카메라 각도, 객체 외형, 배경 복잡도, 클래스 분포의 차이도 평가 결과에 영향을 미칠 수 있다. 의미 있는 모델 비교를 위해서는 동일한 테스트 데이터셋과 일관된 주석 및 평가 절차가 필요하다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서는 범용 벤치마크 지표에만 의존하기보다 실제 검사 요구 사항을 반영하여 평가해야 한다. 컨베이어 벨트 검사 시스템에서는 바운딩 박스의 위치를 극도로 정밀하게 맞추는 것보다 모든 제품을 빠짐없이 탐지하는 것이 더 중요할 수 있다. 반면 로봇 조작(Robotic Manipulation)에서는 객체 위치가 파지 계획(Grasp Planning)에 직접적인 영향을 미치므로 정확한 위치 추정이 필요하다. 따라서 정밀도, 재현율, IoU 임계값의 상대적 중요성은 실제 운영 작업에 따라 결정해야 한다.

컨베이어 벨트에서 이동하는 제품을 탐지하는 산업 시스템을 생각해 보자. 제품을 놓치면 잘못된 수량 계산이 발생하거나 후속 자동 분류 작업이 방해받을 수 있으므로 재현율이 중요한 지표가 된다. 잘못된 탐지 결과가 불필요한 로봇 동작을 유발한다면 정밀도 역시 중요하다. 탐지된 바운딩 박스를 사용하여 객체 크기를 추정하거나 조작 영역을 결정한다면 더욱 엄격한 IoU 요구 사항이 필요할 수 있다. 따라서 평가 프로토콜은 실제 시스템 수준의 결과를 반영해야 한다.

로보틱스와 Physical AI 시스템에서는 탐지 지표를 시간적 안정성(Temporal Stability) 및 추적 성능(Tracking Performance)과 함께 고려해야 한다. 프레임 단위 mAP가 높은 탐지기라도 연속된 비디오 프레임에서 불안정한 바운딩 박스를 생성할 수 있다. 이러한 불안정성은 객체 추적, 운동 추정, 장애물 회피, 조작 계획에 영향을 미칠 수 있다. 탐지 품질을 추적 지표 및 시간적 일관성과 함께 평가하면 시스템 성능을 더욱 현실적으로 판단할 수 있다.

추론 속도와 계산 효율성은 mAP나 IoU에 직접적으로 반영되지 않지만, 엔지니어링 측면에서 필수적인 고려 사항이다. 두 탐지기는 유사한 mAP를 달성하면서도 추론 지연 시간, GPU 메모리 요구량, 처리량에서 상당한 차이를 보일 수 있다. 실시간 응용 분야에서는 탐지 품질과 실행 성능을 모두 평가해야 한다. 측정에는 이미지 전처리, 모델 추론, 신뢰도 필터링, NMS, 결과 전달을 포함한 전체 처리 파이프라인이 포함되어야 한다.

재현 가능한 객체 탐지 평가(Reproducible Object Detection Evaluation)를 위해서는 데이터셋 분할, 모델 설정, 신뢰도 처리, 지표 구현이 일관되어야 한다. 정보 누출(Information Leakage)을 방지하기 위해 학습, 검증, 테스트 데이터셋을 적절하게 분리해야 한다. 하이퍼파라미터는 검증 데이터를 사용하여 선택하고, 최종 성능은 독립적인 테스트 데이터셋에서 보고해야 한다. 서로 다른 모델을 비교할 때는 동일한 이미지 해상도, 전처리 절차, 평가 소프트웨어를 사용해야 한다.

검증 지표(Validation Metric)와 테스트 지표(Test Metric)의 차이도 특히 중요하다. 검증 mAP는 개발 과정에서 모델 설정을 선택하고, 수렴을 모니터링하며, 과적합(Overfitting)을 식별하는 데 사용된다. 테스트 mAP는 모델 개발이 완료된 후 일반화 성능(Generalization Performance)을 독립적으로 추정하는 데 사용된다. 테스트 데이터셋을 대상으로 반복적으로 최적화 결정을 내리면 평가 편향(Evaluation Bias)이 발생하여 지나치게 낙관적인 성능 추정값을 얻을 수 있다. 따라서 신뢰할 수 있는 벤치마크에서는 최종 평가를 위해 테스트 데이터셋을 별도로 보존해야 한다.

종합적인 평가 보고서(Comprehensive Evaluation Report)는 전체 지표뿐만 아니라 클래스별 AP, 여러 IoU 임계값에서의 mAP, 정밀도, 재현율, 대표적인 실패 사례를 포함해야 한다. 또한 객체 크기, 이미지 조건, 관련 운영 시나리오에 따른 탐지 결과를 분석해야 한다. 이러한 정량적 측정과 정성적 오류 분석(Qualitative Error Analysis)을 결합하면 모델이 왜 우수하거나 낮은 성능을 보이는지 설명하고 구체적인 개선 기회를 식별할 수 있다.

탐지 지표를 해석할 때는 각 측정 방식의 한계를 항상 고려해야 한다. 높은 mAP 값이 반드시 특정 산업 또는 로봇 응용 분야에 모델이 적합하다는 것을 보장하지는 않는다. 비정상적인 조명, 심한 가림, 예상하지 못한 객체 방향, 실시간 처리 제약 조건에서는 성능이 낮을 수 있다. 마찬가지로 mAP가 약간 낮은 모델이라도 실제 배포 환경에서 더 높은 재현율, 짧은 지연 시간, 안정적인 예측을 제공한다면 운영 측면에서 더 높은 가치를 가질 수 있다.

IoU, 정밀도, 재현율, AP, mAP는 현대 객체 탐지를 위한 기본적인 평가 프레임워크를 구성한다. IoU는 기하학적 중첩도를 측정하고, 정밀도는 긍정 예측의 신뢰성을 측정하며, 재현율은 실제 객체 중 성공적으로 탐지한 비율을 측정한다. 평균 정밀도는 개별 범주의 정밀도-재현율 관계를 요약하고, 평균 평균 정밀도는 여러 범주에 걸친 결과를 종합한다. 다중 임계값 평가, 객체 크기 분석, 계산 성능 측정과 함께 이러한 지표는 객체 탐지 시스템을 평가하고 비교하며 개선하기 위한 포괄적인 기반을 제공한다.

## 10.07 Custom Detection Dataset Workflow [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

A custom object detection dataset workflow is a systematic process for collecting, organizing, annotating, validating, and preparing image data for training and evaluating object detection models. Unlike image classification datasets, which generally assign one category label to an entire image, object detection datasets require individual objects to be identified through bounding boxes and category labels. The quality of this workflow directly influences model accuracy, generalization, and reliability in practical applications.

The development of a custom detection dataset should begin with a clear definition of the target application. The intended operating environment, object categories, camera characteristics, expected object sizes, and detection requirements must be understood before collecting data. For example, an industrial inspection system may need to detect products, components, defects, or foreign objects on a conveyor belt. These requirements determine the dataset structure, annotation rules, image resolution, and evaluation criteria.

A detection dataset should represent the visual conditions that the model will encounter during actual deployment. Images collected under ideal laboratory conditions may not adequately represent variations in illumination, background, object orientation, occlusion, motion blur, and camera positioning. A model trained exclusively on clean images may perform well during development but fail when exposed to unexpected operating conditions. Dataset collection should therefore prioritize realistic environmental diversity.

The first major activity is defining the object taxonomy. A taxonomy specifies the categories that the detection model must recognize and establishes consistent semantic boundaries between them. Each category should have a clear definition, including its visual characteristics and inclusion or exclusion criteria. Categories that are visually indistinguishable or ambiguously defined can introduce annotation inconsistencies and reduce the effectiveness of supervised learning.

The number of object categories should reflect the actual operational requirements rather than an unnecessarily complicated classification structure. Excessively detailed categories may create difficulties when objects have subtle visual differences or insufficient training examples. Conversely, overly broad categories may prevent the model from distinguishing objects that require different downstream actions. A practical taxonomy balances semantic clarity, visual separability, annotation consistency, and application requirements.

The dataset design should also define how individual object instances are treated. If several objects of the same category appear in one image, each instance should normally receive its own bounding box. This instance-level annotation allows the detector to learn the positions of multiple objects independently. Objects that overlap or partially obscure one another should be annotated according to consistent rules so that the model receives reliable spatial supervision.

Image collection can use industrial cameras, conventional digital cameras, video recordings, public datasets, or synthetic image generation. The selection depends on the target application, data availability, privacy requirements, and expected visual conditions. Industrial cameras are especially useful when the deployment environment requires fixed mounting positions, controlled exposure, consistent image resolution, and stable acquisition timing. Data collected from the actual production environment generally provides the most relevant representation of operational conditions.

Video recordings can be an efficient source of detection images because a single recording contains numerous object appearances and environmental variations. However, extracting every consecutive frame can produce highly redundant training samples. Adjacent frames often contain nearly identical object positions and backgrounds, providing limited additional information. Frame sampling should therefore consider temporal intervals, object movement, scene changes, and variations in object appearance.

Image collection should deliberately include difficult examples. These may involve partially occluded objects, objects near image boundaries, unusual orientations, overlapping instances, low illumination, reflective surfaces, and cluttered backgrounds. Such examples help the model learn more robust visual representations. However, difficult samples should still contain sufficient visual information for reliable annotation. Images that are too ambiguous may introduce contradictory supervision rather than improve model generalization.

The dataset should also include negative images containing no target objects. These images help the model learn the distinction between relevant objects and background patterns. In industrial environments, negative samples may include empty conveyor belts, packaging materials, machine structures, shadows, reflections, and unrelated products. A suitable quantity of negative images improves the detector\'s ability to avoid false positive predictions in realistic operating conditions.

Image quality must be controlled during collection. Excessive motion blur, incorrect focus, severe overexposure, compression artifacts, and insufficient resolution can make object boundaries difficult to identify. Some degraded images may be useful when similar conditions occur during actual deployment, but they should not dominate the dataset. Image quality requirements should be established according to the expected camera configuration and the smallest objects that the model must detect.

After collection, images should be organized into a consistent directory structure. A typical object detection dataset contains separate image and annotation directories, with corresponding training, validation, and test partitions. Each image should have an associated annotation file or equivalent structured label representation. Consistent naming conventions make it easier to identify corresponding files, trace data sources, and automate preprocessing and validation.

The YOLO dataset format is widely used in practical detection workflows. Each image generally has a corresponding text annotation file containing one line for each object instance. A typical annotation line includes the class identifier and normalized bounding box coordinates representing the center position, width, and height. The normalized values are calculated relative to the image dimensions, allowing the same annotation format to support different image resolutions.

In the YOLO format, class identifiers are usually represented as integer values beginning at zero. The coordinate values are normalized to a range between zero and one. This representation makes annotations independent of the original pixel dimensions. However, the class identifier must consistently correspond to the category definition in the dataset configuration file. Incorrect category indexing can cause the model to learn the wrong semantic mapping even when bounding box coordinates are correct.

Other annotation formats are also widely used. COCO JSON provides a structured representation containing image identifiers, category definitions, bounding boxes, segmentation information, and additional metadata. Pascal VOC uses XML files to describe object categories and bounding box coordinates in pixel units. Different frameworks may support different formats directly or require conversion utilities. The selected format should be compatible with the training framework and downstream evaluation tools.

A dataset configuration file defines the locations of training, validation, and test images together with the category names and their corresponding identifiers. In YOLO-based workflows, this configuration is commonly stored in a YAML file. The configuration should be version-controlled and maintained alongside the annotations. Any modification to category names, class ordering, or directory paths should be documented because these changes can affect training results and model compatibility.

Data partitioning is a critical stage in custom detection dataset development. The training dataset is used to optimize model parameters, the validation dataset is used to monitor performance and select configurations, and the test dataset is reserved for independent final evaluation. A common starting point is to allocate approximately 70--80 percent of the data for training, 10--15 percent for validation, and the remaining 10--15 percent for testing. The appropriate proportions depend on dataset size and application requirements.

Random image-level splitting is not always sufficient, especially when images originate from video sequences or repeated production sessions. If nearly identical frames appear in both training and validation datasets, the validation results may become artificially optimistic. A more reliable approach groups images according to recording sessions, production batches, camera positions, or acquisition dates before assigning them to different partitions. This reduces data leakage and provides a more realistic estimate of generalization.

Data leakage occurs when information from the validation or test dataset becomes indirectly available during model training. For example, adjacent video frames, duplicated images, or different versions of the same original image may be distributed across separate partitions. Such overlap allows the model to encounter nearly identical visual patterns during training and evaluation. Preventing leakage is essential for obtaining trustworthy performance measurements.

Annotation is one of the most important and labor-intensive stages of a custom detection workflow. Every target object must be assigned the correct category and a bounding box that accurately represents its visible spatial extent. Annotation guidelines should define how to handle partially visible objects, truncated objects, overlapping instances, uncertain boundaries, and extremely small objects. Consistent guidelines reduce subjective differences between annotators.

Bounding box placement should follow a consistent geometric rule. In most detection datasets, the box should tightly enclose the visible object without including excessive background regions. Boxes that are too large may introduce background information into the object representation, while boxes that are too small may exclude meaningful object features. Both situations can reduce localization accuracy and create inconsistent training signals.

Partially occluded objects require particular attention. If an object remains sufficiently recognizable, it is generally useful to annotate its visible extent according to the dataset\'s annotation policy. Fully invisible or highly ambiguous objects may need to be excluded or handled through a specific ignore policy. The chosen rule must be applied consistently across the dataset so that the model does not receive conflicting supervision.

For objects located near image boundaries, bounding boxes should be clipped to the valid image region when required by the annotation format. The resulting coordinates must remain within the image dimensions. Invalid coordinates, negative widths, zero-sized boxes, and boxes extending beyond the image can cause training errors or silently corrupt the learning process. Automated annotation validation should identify these conditions before training begins.

Annotation tools can significantly improve productivity. Common tools include CVAT, Label Studio, LabelImg, and Roboflow. These platforms support bounding box drawing, category assignment, annotation review, and export into common dataset formats. Some tools also provide collaboration features and automated annotation assistance. However, automated suggestions must be reviewed by human annotators because incorrect pseudo-labels can propagate errors throughout the training dataset.

Pre-annotation using a pretrained object detector can reduce manual labeling effort. A pretrained model generates initial bounding boxes and category predictions, which annotators then correct. This approach is particularly useful when the custom dataset contains many visually similar objects or repeated production scenes. The quality of pre-annotations depends on how closely the pretrained model\'s categories and visual characteristics match the target application.

Annotation quality assurance should include both automated checks and human review. Automated validation can detect missing annotation files, invalid class identifiers, malformed coordinates, duplicate entries, and empty files. Visual inspection can reveal inaccurate bounding boxes, incorrect categories, missed objects, and inconsistent annotation policies. A combination of these methods is more reliable than depending exclusively on either automated validation or manual inspection.

Inter-annotator consistency is important when multiple people contribute to a dataset. Different annotators may interpret object boundaries, partial visibility, or category definitions differently. A shared annotation guideline and representative reference examples help reduce these differences. Periodic cross-review of independently annotated images can reveal systematic inconsistencies and improve the overall quality of the dataset.

Class distribution should be analyzed before model training. Some categories may contain significantly more examples than others, creating class imbalance. A detector trained on an imbalanced dataset may become biased toward frequent categories and perform poorly on rare classes. The analysis should consider not only the number of images per category but also the number of annotated instances, object sizes, and diversity of visual conditions.

Class imbalance can be addressed through additional data collection, targeted sampling, data augmentation, and training strategies that account for category frequency. However, balancing class counts should not be performed mechanically. Rare categories may naturally occur less frequently in the deployment environment. The objective is to ensure that the model learns sufficient visual variation for each important category while preserving a dataset distribution that reflects realistic operating conditions.

Object size distribution should also be examined. A dataset may contain many images but still provide insufficient examples of small or distant objects. The number of instances per category should therefore be analyzed together with bounding box area, aspect ratio, and image position. This analysis helps identify whether the detector has adequate examples of objects at different scales and locations.

Exploratory data analysis can reveal additional dataset characteristics. Useful measurements include image resolution, aspect ratio, color distribution, illumination conditions, object density, bounding box dimensions, and category frequency. Visualizing representative samples from each category can help identify duplicate images, unusual backgrounds, inconsistent camera conditions, and annotation problems. These analyses should be performed before expensive model training begins.

Data preprocessing should preserve the geometric relationship between images and annotations. Resizing, cropping, padding, and letterboxing must be applied consistently so that bounding boxes remain aligned with their corresponding objects. When images are resized, normalized bounding box coordinates can remain unchanged if the image and annotation are transformed proportionally. When cropping or geometric transformations are applied, the bounding box coordinates must be updated accordingly.

Data augmentation is an important technique for improving model generalization. Common transformations include horizontal flipping, scaling, translation, color adjustment, random cropping, and mosaic augmentation. These methods increase visual diversity and help the model learn object representations that are less sensitive to specific image conditions. However, augmentation should reflect realistic deployment variations rather than introducing transformations that are physically impossible or semantically misleading.

For industrial detection, augmentation policies should be selected according to the camera and production environment. Changes in brightness, contrast, color temperature, and moderate geometric transformations may represent realistic operating variations. Excessive rotation or perspective distortion may be inappropriate when objects always maintain a fixed orientation on a conveyor belt. Similarly, horizontal flipping should be avoided when object direction or asymmetric markings carry important semantic information.

Mosaic augmentation combines multiple images into one training sample, creating scenes with objects at different positions and scales. This can improve the model\'s ability to detect objects under diverse spatial arrangements. Mixup combines image samples and their associated labels to introduce additional training variation. Although these techniques can improve generalization, their effectiveness depends on the target dataset and model architecture. Excessive augmentation may reduce the realism of training samples and negatively affect localization accuracy.

The dataset should be divided into training, validation, and test partitions before applying augmentation. Augmentation should generally be applied dynamically to training samples during the training process rather than generating transformed copies that are distributed across different partitions. Validation and test images should normally retain their original visual characteristics, except for the deterministic preprocessing required by the model. This ensures that evaluation reflects performance on realistic, unseen data.

After dataset preparation, an initial training run should be performed to verify the complete workflow. A relatively small model and a limited number of training epochs can be used for this initial experiment. The objective is to confirm that images load correctly, annotations are interpreted properly, class identifiers match the configuration, and the model can learn meaningful detection patterns. This initial experiment is often called a baseline or smoke test.

Training results should be monitored using classification loss, bounding box regression loss, objectness loss where applicable, precision, recall, and mAP. The evolution of training and validation metrics can reveal underfitting, overfitting, and optimization problems. For example, decreasing training loss accompanied by stagnant validation mAP may indicate that the model is memorizing training samples without improving generalization. These observations can guide adjustments to data quality, augmentation, and model configuration.

Error analysis should be conducted after the initial training stage. False positive predictions may reveal background patterns that resemble target objects. False negatives may indicate insufficient examples of small, occluded, or visually unusual instances. Poor localization may suggest inconsistent bounding box annotations or insufficient image resolution. Examining actual prediction results is essential because aggregate metrics alone cannot explain the specific causes of model failure.

A confusion matrix can help identify category-level classification errors. Precision-recall curves reveal the relationship between detection sensitivity and false positive behavior. Per-class AP provides information about the relative difficulty of individual categories. In addition, detection results should be inspected across different object sizes, illumination conditions, and environmental scenarios. This analysis helps determine whether the next improvement should focus on data collection, annotation refinement, model architecture, or training parameters.

Dataset versioning is essential for reproducibility. Each dataset revision should have a unique identifier or version number, together with information about its image sources, annotation changes, category definitions, partitioning rules, and preprocessing procedures. When model performance changes, the dataset version should be recorded alongside the model configuration and training results. This makes it possible to determine whether improvements resulted from architectural changes, training adjustments, or dataset modifications.

Data provenance should also be maintained. Each image may be associated with information such as its acquisition date, camera identifier, production line, recording session, source dataset, and environmental conditions. Such metadata supports more detailed analysis of model performance across different operating scenarios. It also helps identify problematic data sources and reproduce specific experiments when unexpected behavior occurs.

A production-ready dataset workflow should include continuous data improvement. After deployment, the detector may encounter new object appearances, environmental changes, previously unseen backgrounds, or new categories. These observations can be collected and reviewed to identify gaps in the original dataset. Carefully selected real-world samples can then be incorporated into a new dataset version, followed by annotation, validation, retraining, and regression testing.

Active learning can make this improvement process more efficient. Instead of labeling every newly collected image, an active learning strategy selects samples that are likely to provide the greatest learning value. Images with low prediction confidence, disagreement between models, unusual visual characteristics, or potentially missed objects may be prioritized for human annotation. This approach can reduce labeling costs while improving the diversity and information content of the dataset.

Synthetic data can complement real-world image collection when certain object appearances or operating conditions are difficult to capture. Computer-generated images, rendered scenes, and composited objects can provide additional examples of rare conditions. Synthetic data is especially useful for exploring variations in object orientation, lighting, background, and spatial arrangement. However, synthetic samples should be validated against real-world images because differences in texture, reflection, noise, and rendering characteristics may create a domain gap.

Domain adaptation becomes important when the training dataset and deployment environment differ significantly. A model trained using images from one camera may experience reduced accuracy when deployed with another camera that has different resolution, color response, lens distortion, or exposure characteristics. Similarly, changes in production equipment or environmental conditions may alter the visual distribution. Additional data collection, fine-tuning, and systematic domain validation can help reduce these differences.

For an industrial object detection system, the workflow should ultimately be connected to the complete perception pipeline. Detection results may be consumed by object tracking, product classification, weight estimation, robotic sorting, or manipulation systems. Therefore, dataset design should consider not only whether an object can be detected but also whether its bounding box provides sufficient information for downstream processing. The annotation strategy and evaluation criteria should reflect the requirements of the complete application.

A reliable custom detection dataset workflow is not a one-time data preparation activity but an iterative engineering process. Data collection, taxonomy design, annotation, validation, preprocessing, augmentation, training, evaluation, and dataset revision must work together as a consistent system. Weaknesses in any stage can propagate into model behavior and reduce deployment reliability. Maintaining traceability and reproducibility across these stages is essential for long-term development.

The overall objective is to create a dataset that accurately represents the target environment, provides consistent object-level supervision, and supports meaningful performance evaluation. A carefully designed workflow enables detection models to learn robust visual features, generalize to unseen operating conditions, and provide reliable predictions for downstream applications. This foundation is essential for building production-grade computer vision systems in industrial automation, robotics, autonomous platforms, and Physical AI environments.

사용자 정의 객체 탐지 데이터셋 워크플로(Custom Object Detection Dataset Workflow)는 객체 탐지 모델을 학습하고 평가하기 위해 이미지 데이터를 수집하고, 구성하고, 주석 처리하고, 검증하고, 준비하는 체계적인 과정이다. 이미지 분류 데이터셋(Image Classification Dataset)은 일반적으로 이미지 전체에 하나의 범주 레이블을 할당하지만, 객체 탐지 데이터셋은 개별 객체를 바운딩 박스(Bounding Box)와 범주 레이블(Category Label)을 통해 식별해야 한다. 이러한 워크플로의 품질은 실제 응용 환경에서 모델의 정확도, 일반화 성능(Generalization), 신뢰성에 직접적인 영향을 미친다.

사용자 정의 탐지 데이터셋 개발은 대상 응용 분야를 명확하게 정의하는 것에서 시작해야 한다. 실제 운영 환경, 객체 범주, 카메라 특성, 예상 객체 크기, 탐지 요구 사항을 데이터 수집 전에 이해해야 한다. 예를 들어 산업 검사 시스템은 컨베이어 벨트에서 제품, 부품, 결함 또는 이물질을 탐지해야 할 수 있다. 이러한 요구 사항은 데이터셋 구조, 주석 규칙, 이미지 해상도, 평가 기준을 결정한다.

탐지 데이터셋은 모델이 실제 배포 환경에서 접하게 될 시각적 조건을 대표해야 한다. 이상적인 실험실 환경에서 수집한 이미지는 조명, 배경, 객체 방향, 가림(Occlusion), 모션 블러(Motion Blur), 카메라 위치의 변화를 충분히 반영하지 못할 수 있다. 깨끗한 이미지만으로 학습된 모델은 개발 과정에서는 우수한 성능을 보이더라도 예상하지 못한 운영 조건에 노출되면 실패할 수 있다. 따라서 데이터 수집에서는 현실적인 환경적 다양성을 우선적으로 고려해야 한다.

첫 번째 주요 작업은 객체 분류 체계(Object Taxonomy)를 정의하는 것이다. 분류 체계는 탐지 모델이 인식해야 하는 범주를 명시하고 범주 사이의 일관된 의미적 경계를 설정한다. 각 범주는 시각적 특성과 포함 및 제외 기준을 비롯한 명확한 정의를 가져야 한다. 시각적으로 구분하기 어렵거나 모호하게 정의된 범주는 주석의 일관성 문제를 일으키고 지도 학습(Supervised Learning)의 효과를 감소시킬 수 있다.

객체 범주의 수는 불필요하게 복잡한 분류 구조가 아니라 실제 운영 요구 사항을 반영해야 한다. 지나치게 세분화된 범주는 객체 사이의 시각적 차이가 미묘하거나 학습 예제가 충분하지 않을 때 어려움을 발생시킬 수 있다. 반대로 지나치게 광범위한 범주는 후속 작업에서 서로 다른 처리가 필요한 객체를 구분하지 못하게 할 수 있다. 실용적인 분류 체계는 의미적 명확성, 시각적 구분 가능성, 주석 일관성, 응용 요구 사항 사이에서 균형을 유지해야 한다.

데이터셋 설계에서는 개별 객체 인스턴스(Object Instance)를 어떻게 처리할 것인지도 정의해야 한다. 하나의 이미지에 동일한 범주의 객체가 여러 개 존재한다면 일반적으로 각 인스턴스에 개별 바운딩 박스를 할당해야 한다. 이러한 인스턴스 수준 주석(Instance-Level Annotation)을 통해 탐지기는 여러 객체의 위치를 독립적으로 학습할 수 있다. 서로 겹치거나 일부가 가려진 객체는 모델에 신뢰할 수 있는 공간적 지도 신호(Spatial Supervision)를 제공하도록 일관된 규칙에 따라 주석 처리해야 한다.

이미지 수집에는 산업용 카메라, 일반 디지털 카메라, 비디오 녹화, 공개 데이터셋, 합성 이미지 생성(Synthetic Image Generation)을 활용할 수 있다. 선택은 대상 응용 분야, 데이터 가용성, 개인정보 보호 요구 사항, 예상되는 시각적 조건에 따라 달라진다. 산업용 카메라는 고정된 장착 위치, 제어된 노출, 일관된 이미지 해상도, 안정적인 영상 획득 타이밍이 필요한 배포 환경에서 특히 유용하다. 실제 생산 환경에서 수집한 데이터는 일반적으로 운영 조건을 가장 적절하게 반영한다.

비디오 녹화는 하나의 녹화 영상에 다양한 객체 외형과 환경적 변화가 포함되므로 탐지 이미지를 확보하는 효율적인 데이터 소스가 될 수 있다. 그러나 연속된 모든 프레임을 추출하면 매우 중복된 학습 샘플이 생성될 수 있다. 인접한 프레임은 객체 위치와 배경이 거의 동일한 경우가 많아 추가적인 정보를 제한적으로 제공한다. 따라서 프레임 샘플링(Frame Sampling)은 시간적 간격, 객체 움직임, 장면 변화, 객체 외형의 차이를 고려해야 한다.

이미지 수집에는 의도적으로 어려운 사례도 포함해야 한다. 부분적으로 가려진 객체, 이미지 경계에 위치한 객체, 비정상적인 방향의 객체, 서로 겹치는 인스턴스, 낮은 조도, 반사 표면, 복잡한 배경 등이 이에 해당한다. 이러한 사례는 모델이 더욱 강건한 시각적 표현을 학습하는 데 도움이 된다. 다만 어려운 샘플도 신뢰할 수 있는 주석이 가능할 만큼 충분한 시각적 정보를 포함해야 한다. 지나치게 모호한 이미지는 모델의 일반화 성능을 개선하기보다 상충하는 학습 신호를 발생시킬 수 있다.

대상 객체가 전혀 포함되지 않은 부정 이미지(Negative Image)도 데이터셋에 포함해야 한다. 이러한 이미지는 모델이 관련 객체와 배경 패턴을 구분하도록 학습하는 데 도움이 된다. 산업 환경에서 부정 샘플은 빈 컨베이어 벨트, 포장재, 기계 구조물, 그림자, 반사, 관련 없는 제품 등을 포함할 수 있다. 적절한 수의 부정 이미지는 실제 운영 조건에서 오탐(False Positive)을 방지하는 탐지기의 능력을 향상시킨다.

이미지 수집 과정에서는 이미지 품질을 관리해야 한다. 과도한 모션 블러, 잘못된 초점, 심각한 과다 노출, 압축 아티팩트, 부족한 해상도는 객체 경계를 식별하기 어렵게 만들 수 있다. 실제 배포 환경에서 유사한 조건이 발생한다면 일부 저하된 이미지도 유용할 수 있지만, 이러한 이미지가 데이터셋의 대부분을 차지해서는 안 된다. 이미지 품질 요구 사항은 예상되는 카메라 구성과 모델이 탐지해야 하는 최소 객체 크기에 따라 설정해야 한다.

이미지 수집이 완료되면 일관된 디렉터리 구조로 데이터를 구성해야 한다. 일반적인 객체 탐지 데이터셋은 학습, 검증, 테스트 분할에 해당하는 이미지 디렉터리와 주석 디렉터리를 각각 포함한다. 각 이미지에는 대응하는 주석 파일 또는 구조화된 레이블 표현이 있어야 한다. 일관된 파일 명명 규칙은 대응 파일을 식별하고 데이터 출처를 추적하며 전처리와 검증을 자동화하는 데 도움이 된다.

YOLO 데이터셋 형식(YOLO Dataset Format)은 실제 객체 탐지 워크플로에서 널리 사용된다. 일반적으로 각 이미지에는 하나의 텍스트 주석 파일이 대응되며, 각 객체 인스턴스에 대해 한 줄씩 기록한다. 일반적인 주석 행에는 클래스 식별자(Class Identifier)와 객체의 중심 위치, 너비, 높이를 나타내는 정규화된 바운딩 박스 좌표(Normalized Bounding Box Coordinates)가 포함된다. 정규화된 값은 이미지 크기를 기준으로 계산되므로 동일한 주석 형식을 서로 다른 이미지 해상도에 적용할 수 있다.

YOLO 형식에서 클래스 식별자는 일반적으로 0부터 시작하는 정수로 표현한다. 좌표값은 0과 1 사이의 범위로 정규화된다. 이러한 표현은 원본 이미지의 픽셀 크기와 무관하게 주석을 사용할 수 있도록 한다. 그러나 클래스 식별자는 데이터셋 설정 파일에 정의된 범주와 일관되게 대응해야 한다. 바운딩 박스 좌표가 올바르더라도 클래스 인덱싱이 잘못되면 모델은 잘못된 의미적 매핑을 학습할 수 있다.

다른 주석 형식도 널리 사용된다. COCO JSON은 이미지 식별자, 범주 정의, 바운딩 박스, 세그멘테이션 정보, 추가 메타데이터를 포함하는 구조화된 표현을 제공한다. Pascal VOC는 객체 범주와 픽셀 단위의 바운딩 박스 좌표를 설명하기 위해 XML 파일을 사용한다. 프레임워크에 따라 서로 다른 형식을 직접 지원하거나 변환 유틸리티가 필요할 수 있다. 선택한 형식은 학습 프레임워크 및 후속 평가 도구와 호환되어야 한다.

데이터셋 설정 파일(Dataset Configuration File)은 학습, 검증, 테스트 이미지의 위치와 범주 이름 및 해당 식별자를 정의한다. YOLO 기반 워크플로에서는 일반적으로 이러한 설정을 YAML 파일에 저장한다. 설정 파일은 주석 데이터와 함께 버전 관리해야 한다. 범주 이름, 클래스 순서, 디렉터리 경로를 변경할 경우 학습 결과와 모델 호환성에 영향을 미칠 수 있으므로 반드시 변경 사항을 문서화해야 한다.

데이터 분할(Data Partitioning)은 사용자 정의 탐지 데이터셋 개발에서 중요한 단계이다. 학습 데이터셋(Training Dataset)은 모델 파라미터를 최적화하는 데 사용되며, 검증 데이터셋(Validation Dataset)은 성능을 모니터링하고 모델 설정을 선택하는 데 사용된다. 테스트 데이터셋(Test Dataset)은 독립적인 최종 평가를 위해 보존한다. 일반적인 초기 분할 비율은 전체 데이터의 약 70\\\~80%를 학습에, 10\\\~15%를 검증에, 나머지 10\\\~15%를 테스트에 할당하는 것이다. 적절한 비율은 데이터셋의 크기와 응용 분야의 요구 사항에 따라 달라진다.

이미지가 비디오 시퀀스나 반복적인 생산 세션에서 수집된 경우에는 무작위 이미지 단위 분할(Random Image-Level Splitting)만으로 충분하지 않을 수 있다. 거의 동일한 프레임이 학습 데이터셋과 검증 데이터셋에 동시에 포함되면 검증 결과가 실제보다 지나치게 높아질 수 있다. 더욱 신뢰할 수 있는 방법은 녹화 세션, 생산 배치, 카메라 위치, 수집 날짜를 기준으로 이미지를 그룹화한 다음 서로 다른 분할에 할당하는 것이다. 이를 통해 데이터 누출(Data Leakage)을 줄이고 일반화 성능을 더욱 현실적으로 추정할 수 있다.

데이터 누출(Data Leakage)은 검증 또는 테스트 데이터셋의 정보가 학습 과정에서 간접적으로 사용될 때 발생한다. 예를 들어 인접한 비디오 프레임, 중복 이미지, 동일한 원본 이미지의 서로 다른 버전이 별도의 데이터 분할에 배치될 수 있다. 이러한 중복은 모델이 학습과 평가 과정에서 거의 동일한 시각적 패턴을 접하게 만든다. 신뢰할 수 있는 성능 측정을 위해서는 데이터 누출을 방지하는 것이 필수적이다.

주석 처리(Annotation)는 사용자 정의 객체 탐지 워크플로에서 가장 중요하고 노동 집약적인 단계 중 하나이다. 모든 대상 객체에는 올바른 범주가 할당되어야 하며, 객체의 보이는 공간적 범위를 정확하게 나타내는 바운딩 박스가 지정되어야 한다. 주석 지침(Annotation Guideline)은 부분적으로 보이는 객체, 잘린 객체, 중첩된 인스턴스, 불확실한 경계, 극도로 작은 객체를 처리하는 방법을 정의해야 한다. 일관된 지침은 주석 담당자 사이의 주관적인 차이를 줄인다.

바운딩 박스 배치는 일관된 기하학적 규칙을 따라야 한다. 대부분의 탐지 데이터셋에서는 과도한 배경 영역을 포함하지 않으면서 객체의 보이는 영역을 최대한 밀접하게 둘러싸도록 박스를 지정한다. 박스가 지나치게 크면 객체 표현에 배경 정보가 포함될 수 있고, 지나치게 작으면 중요한 객체 특징이 제외될 수 있다. 두 경우 모두 위치 추정 정확도를 낮추고 일관되지 않은 학습 신호를 발생시킬 수 있다.

부분적으로 가려진 객체는 특별한 주의가 필요하다. 객체를 충분히 식별할 수 있다면 일반적으로 데이터셋의 주석 정책에 따라 보이는 영역을 기준으로 주석을 지정하는 것이 유용하다. 완전히 보이지 않거나 지나치게 모호한 객체는 제외하거나 특정 무시 정책(Ignore Policy)에 따라 처리해야 할 수 있다. 모델에 상충하는 지도 신호가 전달되지 않도록 선택한 규칙을 데이터셋 전체에 일관되게 적용해야 한다.

이미지 경계 근처에 위치한 객체의 경우 주석 형식에서 요구한다면 바운딩 박스를 유효한 이미지 영역으로 잘라내야 한다. 결과 좌표는 이미지 크기 범위 안에 있어야 한다. 잘못된 좌표, 음수 너비, 크기가 0인 박스, 이미지 범위를 벗어나는 박스는 학습 오류를 발생시키거나 학습 과정을 눈에 띄지 않게 손상시킬 수 있다. 따라서 학습을 시작하기 전에 자동화된 주석 검증을 통해 이러한 문제를 식별해야 한다.

주석 도구(Annotation Tool)는 작업 생산성을 크게 향상시킬 수 있다. 일반적으로 사용되는 도구에는 CVAT, Label Studio, LabelImg, Roboflow 등이 있다. 이러한 플랫폼은 바운딩 박스 그리기, 범주 할당, 주석 검토, 일반적인 데이터셋 형식으로의 내보내기를 지원한다. 일부 도구는 협업 기능과 자동 주석 보조 기능도 제공한다. 그러나 잘못된 의사 레이블(Pseudo-Label)이 학습 데이터 전체에 오류를 확산시킬 수 있으므로 자동으로 생성된 제안은 사람이 반드시 검토해야 한다.

사전 학습된 객체 탐지기를 사용한 사전 주석 처리(Pre-Annotation)는 수동 레이블링 작업을 줄일 수 있다. 사전 학습된 모델이 초기 바운딩 박스와 범주 예측을 생성하면 주석 담당자가 이를 수정한다. 이 접근 방식은 사용자 정의 데이터셋에 시각적으로 유사한 객체가 많거나 반복적인 생산 장면이 포함된 경우 특히 유용하다. 사전 주석의 품질은 사전 학습된 모델의 범주와 시각적 특성이 대상 응용 분야와 얼마나 유사한지에 따라 달라진다.

주석 품질 보증(Annotation Quality Assurance)에는 자동화된 검사와 사람의 검토가 모두 포함되어야 한다. 자동 검증은 주석 파일 누락, 잘못된 클래스 식별자, 잘못된 좌표 형식, 중복 항목, 빈 파일을 탐지할 수 있다. 시각적 검사는 부정확한 바운딩 박스, 잘못된 범주, 누락된 객체, 일관되지 않은 주석 정책을 발견할 수 있다. 두 가지 방법을 결합하는 것이 자동 검증이나 수동 검사 중 하나에만 의존하는 것보다 신뢰성이 높다.

여러 사람이 데이터셋 구축에 참여하는 경우 주석 담당자 간 일관성(Inter-Annotator Consistency)이 중요하다. 서로 다른 담당자는 객체 경계, 부분적인 가시성, 범주 정의를 다르게 해석할 수 있다. 공통 주석 지침과 대표적인 참고 사례는 이러한 차이를 줄이는 데 도움이 된다. 독립적으로 주석 처리된 이미지를 정기적으로 교차 검토하면 체계적인 불일치를 발견하고 데이터셋의 전반적인 품질을 개선할 수 있다.

모델 학습 전에 클래스 분포(Class Distribution)를 분석해야 한다. 일부 범주는 다른 범주보다 훨씬 많은 예제를 포함할 수 있으며, 이는 클래스 불균형(Class Imbalance)을 발생시킨다. 불균형 데이터셋으로 학습된 탐지기는 빈번하게 등장하는 범주에 편향되어 희귀 범주에서 낮은 성능을 보일 수 있다. 분석에서는 범주별 이미지 수뿐만 아니라 주석된 객체 인스턴스 수, 객체 크기, 시각적 조건의 다양성도 고려해야 한다.

클래스 불균형은 추가 데이터 수집, 표적 샘플링(Targeted Sampling), 데이터 증강(Data Augmentation), 범주 빈도를 고려하는 학습 전략을 통해 해결할 수 있다. 그러나 클래스 수를 기계적으로 균형화해서는 안 된다. 희귀 범주는 실제 배포 환경에서도 자연스럽게 적게 발생할 수 있다. 중요한 목표는 현실적인 운영 조건을 반영하는 데이터 분포를 유지하면서 모델이 중요한 각 범주에 대해 충분한 시각적 다양성을 학습하도록 하는 것이다.

객체 크기 분포(Object Size Distribution)도 분석해야 한다. 데이터셋에 많은 이미지가 포함되어 있더라도 작은 객체나 멀리 떨어진 객체에 대한 예제가 부족할 수 있다. 따라서 범주별 객체 인스턴스 수와 함께 바운딩 박스 면적, 종횡비(Aspect Ratio), 이미지 내 위치를 분석해야 한다. 이러한 분석은 탐지기가 서로 다른 크기와 위치에 있는 객체를 학습하기에 충분한 사례를 확보했는지 확인하는 데 도움이 된다.

탐색적 데이터 분석(Exploratory Data Analysis, EDA)은 추가적인 데이터셋 특성을 발견할 수 있다. 유용한 측정 항목에는 이미지 해상도, 종횡비, 색상 분포, 조명 조건, 객체 밀도, 바운딩 박스 크기, 범주 빈도가 포함된다. 각 범주의 대표 샘플을 시각화하면 중복 이미지, 비정상적인 배경, 일관되지 않은 카메라 조건, 주석 문제를 식별할 수 있다. 이러한 분석은 많은 비용이 드는 모델 학습을 시작하기 전에 수행해야 한다.

데이터 전처리(Data Preprocessing)는 이미지와 주석 사이의 기하학적 관계를 보존해야 한다. 크기 조정(Resizing), 자르기(Cropping), 패딩(Padding), 레터박스(Letterboxing)는 바운딩 박스가 해당 객체와 정렬된 상태를 유지하도록 일관되게 적용해야 한다. 이미지 크기를 조정할 때 이미지와 주석을 비례적으로 변환한다면 정규화된 바운딩 박스 좌표는 변경하지 않아도 된다. 그러나 자르기나 기하학적 변환을 적용하면 바운딩 박스 좌표도 이에 맞게 업데이트해야 한다.

데이터 증강(Data Augmentation)은 모델의 일반화 성능을 향상시키는 중요한 기법이다. 일반적인 변환에는 수평 반전(Horizontal Flipping), 크기 조정(Scaling), 이동(Translation), 색상 조정(Color Adjustment), 무작위 자르기(Random Cropping), 모자이크 증강(Mosaic Augmentation)이 포함된다. 이러한 방법은 시각적 다양성을 증가시키고 모델이 특정 이미지 조건에 덜 민감한 객체 표현을 학습하도록 돕는다. 그러나 증강은 물리적으로 불가능하거나 의미적으로 오해를 일으키는 변환을 도입하기보다 현실적인 배포 환경의 변화를 반영해야 한다.

산업용 탐지에서는 카메라와 생산 환경에 따라 증강 정책을 선택해야 한다. 밝기, 대비, 색온도 변화와 적절한 기하학적 변환은 현실적인 운영 환경의 변화를 반영할 수 있다. 컨베이어 벨트에서 객체가 항상 고정된 방향을 유지한다면 과도한 회전이나 원근 왜곡은 적절하지 않을 수 있다. 마찬가지로 객체의 방향이나 비대칭적인 표시가 중요한 의미 정보를 포함한다면 수평 반전도 피해야 한다.

모자이크 증강(Mosaic Augmentation)은 여러 이미지를 하나의 학습 샘플로 결합하여 서로 다른 위치와 크기의 객체가 포함된 장면을 생성한다. 이는 모델이 다양한 공간적 배열에서 객체를 탐지하는 능력을 향상시킬 수 있다. 믹스업(Mixup)은 이미지 샘플과 관련 레이블을 결합하여 추가적인 학습 변화를 도입한다. 이러한 기법은 일반화 성능을 향상시킬 수 있지만, 효과는 대상 데이터셋과 모델 아키텍처에 따라 달라진다. 과도한 증강은 학습 샘플의 현실성을 낮추고 위치 추정 정확도에 부정적인 영향을 미칠 수 있다.

증강을 적용하기 전에 데이터셋을 학습, 검증, 테스트 분할로 나누어야 한다. 일반적으로 증강은 서로 다른 데이터 분할에 변환된 복사본을 생성하여 배치하는 방식이 아니라 학습 과정에서 학습 샘플에 동적으로 적용해야 한다. 검증 및 테스트 이미지는 모델에 필요한 결정론적 전처리(Deterministic Preprocessing)를 제외하고 원래의 시각적 특성을 유지해야 한다. 이를 통해 평가가 현실적인 미관측 데이터(Unseen Data)에 대한 성능을 반영하도록 할 수 있다.

데이터셋 준비가 완료되면 전체 워크플로를 검증하기 위한 초기 학습을 수행해야 한다. 비교적 작은 모델과 제한된 학습 에포크를 사용하여 초기 실험을 진행할 수 있다. 이 실험의 목적은 이미지가 올바르게 로드되는지, 주석이 정확하게 해석되는지, 클래스 식별자가 설정과 일치하는지, 모델이 의미 있는 탐지 패턴을 학습할 수 있는지를 확인하는 것이다. 이러한 초기 실험을 일반적으로 기준 실험(Baseline) 또는 스모크 테스트(Smoke Test)라고 한다.

학습 결과는 분류 손실(Classification Loss), 바운딩 박스 회귀 손실(Bounding Box Regression Loss), 해당하는 경우 객체성 손실(Objectness Loss), 정밀도, 재현율, mAP를 사용하여 모니터링해야 한다. 학습 및 검증 지표의 변화는 과소적합(Underfitting), 과적합(Overfitting), 최적화 문제를 드러낼 수 있다. 예를 들어 학습 손실은 감소하지만 검증 mAP가 정체되어 있다면 모델이 일반화 성능을 개선하지 못한 채 학습 샘플을 암기하고 있을 가능성이 있다. 이러한 관찰 결과는 데이터 품질, 증강, 모델 설정을 조정하는 데 활용할 수 있다.

초기 학습 단계가 끝난 후에는 오류 분석(Error Analysis)을 수행해야 한다. 위양성 예측은 대상 객체와 유사한 배경 패턴이 존재함을 나타낼 수 있다. 위음성 예측은 작은 객체, 가려진 객체, 시각적으로 비정상적인 객체에 대한 예제가 부족하다는 것을 의미할 수 있다. 낮은 위치 추정 성능은 일관되지 않은 바운딩 박스 주석이나 부족한 이미지 해상도를 나타낼 수 있다. 실제 예측 결과를 확인하는 것은 중요하며, 종합 지표만으로는 모델 실패의 구체적인 원인을 설명할 수 없다.

혼동 행렬(Confusion Matrix)은 범주 수준의 분류 오류를 식별하는 데 도움이 된다. 정밀도-재현율 곡선(Precision-Recall Curve)은 탐지 민감도와 위양성 동작 사이의 관계를 보여준다. 클래스별 AP는 개별 범주의 상대적인 난이도에 관한 정보를 제공한다. 또한 서로 다른 객체 크기, 조명 조건, 환경적 시나리오에서 탐지 결과를 검사해야 한다. 이러한 분석을 통해 다음 개선 작업이 데이터 수집, 주석 수정, 모델 아키텍처, 학습 파라미터 중 어디에 집중되어야 하는지 판단할 수 있다.

데이터셋 버전 관리(Dataset Versioning)는 재현성을 위해 필수적이다. 각 데이터셋 개정본에는 고유한 식별자 또는 버전 번호를 부여하고 이미지 출처, 주석 변경 사항, 범주 정의, 데이터 분할 규칙, 전처리 절차에 관한 정보를 함께 기록해야 한다. 모델 성능이 변경되면 모델 설정 및 학습 결과와 함께 데이터셋 버전도 기록해야 한다. 이를 통해 성능 향상이 아키텍처 변경, 학습 조정, 데이터셋 수정 중 어느 요인에서 비롯되었는지 확인할 수 있다.

데이터 출처 정보(Data Provenance)도 유지해야 한다. 각 이미지는 수집 날짜, 카메라 식별자, 생산 라인, 녹화 세션, 원본 데이터셋, 환경 조건과 같은 정보와 연결될 수 있다. 이러한 메타데이터는 서로 다른 운영 시나리오에서 모델 성능을 더욱 상세하게 분석할 수 있도록 한다. 또한 문제가 있는 데이터 출처를 식별하고 예상하지 못한 동작이 발생했을 때 특정 실험을 재현하는 데 도움이 된다.

실제 생산에 적용할 수 있는 데이터셋 워크플로는 지속적인 데이터 개선(Continuous Data Improvement)을 포함해야 한다. 배포 이후 탐지기는 새로운 객체 외형, 환경 변화, 이전에 관찰되지 않은 배경, 새로운 범주를 접할 수 있다. 이러한 관찰 결과를 수집하고 검토하여 기존 데이터셋의 부족한 부분을 식별할 수 있다. 신중하게 선택된 실제 운영 샘플은 새로운 데이터셋 버전에 통합할 수 있으며, 이후 주석 처리, 검증, 재학습, 회귀 테스트(Regression Testing)를 수행한다.

능동 학습(Active Learning)은 이러한 개선 과정을 더욱 효율적으로 만들 수 있다. 새롭게 수집된 모든 이미지에 레이블을 지정하는 대신, 능동 학습 전략은 가장 높은 학습 가치를 제공할 가능성이 있는 샘플을 선택한다. 낮은 예측 신뢰도, 모델 간 예측 불일치, 비정상적인 시각적 특성, 잠재적으로 누락된 객체를 포함하는 이미지는 사람의 주석 작업을 위해 우선적으로 선택할 수 있다. 이러한 접근 방식은 데이터셋의 다양성과 정보량을 향상시키면서 레이블링 비용을 줄일 수 있다.

합성 데이터(Synthetic Data)는 특정 객체 외형이나 운영 조건을 실제 환경에서 수집하기 어려울 때 실제 이미지 수집을 보완할 수 있다. 컴퓨터 생성 이미지, 렌더링 장면, 객체 합성 이미지는 희귀한 조건에 대한 추가 예제를 제공할 수 있다. 합성 데이터는 객체 방향, 조명, 배경, 공간적 배열의 변화를 탐색하는 데 특히 유용하다. 그러나 텍스처, 반사, 노이즈, 렌더링 특성의 차이로 인해 도메인 격차(Domain Gap)가 발생할 수 있으므로 합성 샘플을 실제 이미지와 비교하여 검증해야 한다.

학습 데이터셋과 배포 환경이 크게 다르면 도메인 적응(Domain Adaptation)이 중요해진다. 한 카메라의 이미지로 학습된 모델은 해상도, 색상 응답, 렌즈 왜곡, 노출 특성이 다른 카메라에 배포될 때 정확도가 감소할 수 있다. 마찬가지로 생산 장비나 환경 조건의 변화도 시각적 데이터 분포를 바꿀 수 있다. 추가 데이터 수집, 파인튜닝(Fine-Tuning), 체계적인 도메인 검증을 통해 이러한 차이를 줄일 수 있다.

산업용 객체 탐지 시스템에서는 최종적으로 데이터셋 워크플로를 전체 인식 파이프라인(Perception Pipeline)과 연결해야 한다. 탐지 결과는 객체 추적(Object Tracking), 제품 분류(Product Classification), 중량 추정(Weight Estimation), 로봇 분류 작업(Robotic Sorting), 조작 시스템(Manipulation System)에서 활용될 수 있다. 따라서 데이터셋 설계에서는 객체를 탐지할 수 있는지뿐만 아니라 바운딩 박스가 후속 처리에 충분한 정보를 제공하는지도 고려해야 한다. 주석 전략과 평가 기준은 전체 응용 시스템의 요구 사항을 반영해야 한다.

신뢰할 수 있는 사용자 정의 탐지 데이터셋 워크플로는 일회성 데이터 준비 작업이 아니라 반복적인 엔지니어링 프로세스이다. 데이터 수집, 분류 체계 설계, 주석 처리, 검증, 전처리, 증강, 학습, 평가, 데이터셋 개정은 일관된 시스템으로 함께 작동해야 한다. 어느 한 단계의 약점도 모델 동작에 전파되어 배포 신뢰성을 낮출 수 있다. 이러한 단계 전반에서 추적 가능성과 재현성을 유지하는 것은 장기적인 개발에 필수적이다.

전체적인 목표는 대상 환경을 정확하게 반영하고, 일관된 객체 수준 지도 정보를 제공하며, 의미 있는 성능 평가를 지원하는 데이터셋을 구축하는 것이다. 신중하게 설계된 워크플로는 탐지 모델이 강건한 시각적 특징을 학습하고, 미관측 운영 조건에 일반화되며, 후속 응용 시스템에 신뢰할 수 있는 예측을 제공할 수 있도록 한다. 이러한 기반은 산업 자동화(Industrial Automation), 로보틱스(Robotics), 자율 플랫폼(Autonomous Platform), Physical AI 환경에서 실제 생산 수준의 컴퓨터 비전 시스템을 구축하는 데 필수적이다.
