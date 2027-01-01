**Volume 20. Convolutional Neural Networks**


# 15. Advanced CNN Topics

## 15.00 Dilated and Deformable Convolutions

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Conventional convolutional neural networks (CNNs) extract spatial features by applying learnable filters to regularly arranged local regions of an input feature map. Although this mechanism is effective for recognizing textures, edges, and object structures, its fixed sampling geometry limits its ability to capture extensive spatial relationships and irregular object shapes. Dilated and deformable convolutions address these limitations by modifying spatial sampling.

Dilated convolution, also known as atrous convolution, extends the receptive field of a convolutional filter by introducing spaces between its sampling positions. Instead of processing only adjacent pixels or feature values, the filter samples information at predefined intervals. This approach enables a CNN to incorporate broader contextual information without increasing the number of learnable kernel parameters or necessarily reducing spatial resolution.

The dilation rate determines the distance between adjacent sampling positions within a convolutional kernel. A dilation rate of one corresponds to standard convolution, while larger dilation rates introduce increasingly wider sampling intervals. For example, a three-by-three kernel with a dilation rate of two covers an effective five-by-five spatial region while maintaining only nine spatial kernel weights per input-output channel pair.

The effective kernel size of a dilated convolution can be calculated by multiplying the original kernel size minus one by the dilation rate and adding one. Consequently, a three-by-three kernel with a dilation rate of four covers a nine-by-nine region. However, the operation does not directly examine every position within that region. It samples only the locations defined by the dilation pattern.

One important advantage of dilated convolution is its ability to expand the receptive field without relying exclusively on pooling or strided convolution. Conventional downsampling operations increase contextual coverage but reduce the spatial resolution of intermediate feature maps. Although this reduction is useful for classification, it can eliminate important spatial details required for segmentation, localization, and precise boundary estimation.

Dilated convolution is particularly valuable in semantic segmentation, where predictions must be generated for individual image pixels. Architectures such as DeepLab employ atrous convolution to capture contextual information while maintaining relatively dense feature representations. This enables segmentation networks to distinguish objects with similar local appearances by considering their surrounding environments and broader semantic relationships.

Atrous Spatial Pyramid Pooling (ASPP) extends the concept of dilated convolution by processing feature maps through multiple parallel convolutional branches with different dilation rates. Each branch captures information at a different spatial scale. The resulting representations are combined to improve the recognition of objects with varying sizes, structural characteristics, and contextual dependencies within complex visual scenes.

Despite its advantages, dilated convolution introduces a potential limitation known as the gridding effect. When multiple dilated convolutional layers repeatedly use compatible sparse sampling patterns, certain input positions may remain insufficiently represented. This can produce discontinuities in spatial feature extraction and reduce sensitivity to small objects, narrow boundaries, fine textures, and subtle structural variations.

Hybrid dilated convolution addresses the gridding effect by combining different dilation rates across successive layers. Carefully selected dilation patterns improve spatial coverage and reduce repetitive sampling gaps. Standard convolution can also be integrated between dilated layers to preserve local continuity. The resulting architecture balances detailed neighborhood information with broader contextual understanding across multiple spatial scales.

Deformable convolution introduces a different approach to improving spatial feature extraction. Instead of expanding a fixed sampling grid through predefined intervals, it allows sampling positions to change dynamically according to the input feature map. These spatial adjustments enable convolutional filters to adapt their sampling geometry to irregular objects, geometric transformations, and variations in the spatial arrangement of visual features.

In standard convolution, kernel sampling positions remain fixed relative to each output location. Deformable convolution introduces learnable spatial offsets that modify these positions. An additional convolutional branch typically predicts the offsets from the input features, allowing the network to determine where relevant information should be sampled rather than depending exclusively on a predefined rectangular neighborhood.

For a three-by-three deformable convolutional kernel, nine sampling positions are associated with horizontal and vertical offsets. Therefore, a basic offset prediction branch generates eighteen offset values at each output location for a single deformable group. These values dynamically modify the original sampling coordinates, allowing the convolutional operation to concentrate on spatial regions relevant to the target task.

Because predicted offsets are continuous numerical values, deformable convolution frequently samples locations that do not correspond exactly to integer feature map coordinates. Bilinear interpolation is commonly employed to estimate feature values at these fractional positions. This differentiable sampling mechanism enables gradients to propagate through both the convolutional weights and the predicted spatial offsets during backpropagation.

Deformable Convolutional Networks (DCN) demonstrate how adaptive spatial sampling can improve CNN performance on tasks involving substantial geometric variation. Unlike conventional filters that apply identical sampling arrangements across spatial locations, deformable filters can modify their effective receptive fields according to local image content. The network consequently develops more flexible representations of object geometry and spatial structure.

The original deformable convolution mechanism was subsequently extended through modulated deformable convolution, commonly associated with DCNv2. In addition to predicting spatial offsets, this approach estimates modulation coefficients that control the contribution of individual sampling positions. These coefficients allow the network to adjust both where information is collected and how strongly each sampled feature influences the output representation.

Later deformable convolution variants, including DCNv3 and DCNv4, further investigate efficient spatial aggregation, grouped feature processing, and improved computational implementation. These developments demonstrate that adaptive convolution involves more than geometric displacement alone. Its practical effectiveness also depends on how sampled information is weighted, organized across channels, and processed efficiently by modern computing hardware.

The fundamental distinction between dilated and deformable convolution lies in the nature of their sampling geometry. Dilated convolution uses a fixed but expanded sampling pattern determined by a predefined dilation rate. Deformable convolution uses input-dependent sampling positions predicted by the network. The former primarily improves contextual coverage, while the latter primarily improves geometric adaptability and spatial alignment.

These two convolutional mechanisms are not mutually exclusive. A deformable convolution can incorporate a dilated base sampling grid and subsequently adjust its positions through learned offsets. CNN architectures can also employ dilated convolution in contextual feature extraction stages and deformable convolution in localization-sensitive stages. Such combinations provide complementary mechanisms for improving spatial representation.

From a computational perspective, dilated convolution maintains the same number of kernel parameters and theoretical arithmetic operations as standard convolution when input channels, output channels, kernel dimensions, and output resolution remain identical. Nevertheless, maintaining higher-resolution feature maps can increase overall network computation and memory consumption compared with architectures that perform aggressive downsampling.

Deformable convolution generally introduces additional computational overhead because it requires offset prediction, coordinate transformation, interpolation, and irregular feature sampling. Modulated variants also require the estimation and application of modulation coefficients. These operations can increase inference latency and memory access costs, particularly on hardware accelerators optimized primarily for regular convolutional operations.

In object detection, deformable convolution can improve feature alignment for objects exhibiting different aspect ratios, orientations, poses, and structural configurations. Conventional rectangular sampling regions may include substantial background information while failing to capture important object components. Adaptive sampling allows the network to learn more relevant spatial representations, potentially improving classification confidence and bounding box localization accuracy.

Industrial computer vision provides practical applications for both convolutional techniques. Dilated convolution can capture extended contextual relationships across manufacturing surfaces, supporting the recognition of large defects and distributed texture abnormalities. Deformable convolution can adapt to irregular scratches, curved cracks, distorted components, and products whose shapes change during manufacturing or transportation.

In robotics and Physical AI systems, visual observations frequently contain perspective transformations, partial occlusion, changing object orientations, and nonrigid structures. Dilated convolution supports contextual scene understanding by incorporating information from broader spatial regions. Deformable convolution supports adaptive perception by adjusting sampling locations to accommodate variations in object geometry and environmental conditions.

Training deformable convolutional networks requires careful consideration of offset initialization and optimization stability. Offset prediction branches are commonly initialized to produce zero offsets, allowing the network to begin with sampling positions equivalent to conventional convolution. During training, task-specific gradients progressively modify these positions. Monitoring offset magnitudes and sampling behavior can help identify unstable or ineffective adaptations.

When evaluating dilated and deformable convolutional architectures, controlled experiments should compare their performance against standard convolutional baselines. Relevant measurements include classification accuracy, mean average precision, mean Intersection over Union, boundary accuracy, inference latency, and memory consumption. Ablation studies can determine whether improvements originate from expanded contextual coverage, adaptive sampling, or additional model capacity.

Deployment on embedded systems and edge AI platforms requires particular attention to operator compatibility and hardware acceleration. Dilated convolution is widely supported by deep learning frameworks and inference engines, although execution efficiency varies. Deformable convolution may require specialized operators, custom GPU kernels, or inference engine plugins. Model export and numerical consistency should therefore be validated on the target hardware.

Ultimately, dilated and deformable convolutions represent two important extensions of conventional CNN spatial processing. Dilated convolution expands contextual perception through structured sparse sampling, while deformable convolution introduces learnable geometric flexibility through adaptive sampling. Their appropriate integration enables CNNs to develop more expressive spatial representations while balancing accuracy, computational efficiency, and deployment requirements.

기존 합성곱 신경망(Convolutional Neural Network, CNN)은 입력 특징 맵(Input Feature Map)에 규칙적으로 배열된 지역 영역에 학습 가능한 필터(Learnable Filter)를 적용하여 공간 특징(Spatial Feature)을 추출한다. 이러한 방식은 텍스처(Texture), 에지(Edge), 객체 구조(Object Structure)를 인식하는 데 효과적이지만, 고정된 샘플링 구조(Fixed Sampling Geometry)로 인해 넓은 공간적 관계와 불규칙한 객체 형태를 포착하는 능력에는 한계가 있다. 팽창 합성곱(Dilated Convolution)과 변형 합성곱(Deformable Convolution)은 샘플링 방식을 변경하여 이러한 한계를 해결한다.

팽창 합성곱(Dilated Convolution)은 아트러스 합성곱(Atrous Convolution)이라고도 하며, 필터의 샘플링 위치 사이에 간격을 추가하여 합성곱 필터의 수용 영역(Receptive Field)을 확장하는 기법이다. 인접한 픽셀이나 특징 값만 처리하는 대신, 미리 정의된 간격에 따라 정보를 샘플링한다. 이 접근 방식은 학습 가능한 커널 파라미터(Learnable Kernel Parameter)의 개수를 증가시키지 않으면서 더 넓은 문맥 정보(Contextual Information)를 반영할 수 있으며, 반드시 공간 해상도(Spatial Resolution)를 감소시킬 필요도 없다.

팽창률(Dilation Rate)은 합성곱 커널 내부에서 인접한 샘플링 위치 사이의 간격을 결정한다. 팽창률이 1이면 일반 합성곱(Standard Convolution)과 동일하며, 팽창률이 커질수록 샘플링 간격이 넓어진다. 예를 들어, 팽창률이 2인 3×3 커널은 입력 채널과 출력 채널 사이에 9개의 공간 커널 가중치(Spatial Kernel Weight)만 유지하면서 실질적으로 5×5 영역을 처리한다.

팽창 합성곱의 유효 커널 크기(Effective Kernel Size)는 원래 커널 크기에서 1을 뺀 값에 팽창률을 곱한 후 1을 더하여 계산할 수 있다. 따라서 팽창률이 4인 3×3 커널은 9×9 영역을 포함한다. 그러나 해당 영역의 모든 위치를 직접 처리하는 것은 아니다. 실제로는 팽창 패턴(Dilation Pattern)에 의해 지정된 위치만 샘플링한다.

팽창 합성곱의 중요한 장점은 풀링(Pooling)이나 스트라이드 합성곱(Strided Convolution)에만 의존하지 않고 수용 영역을 확장할 수 있다는 점이다. 기존의 다운샘플링(Downsampling) 연산은 문맥 정보를 확장하지만 중간 특징 맵의 공간 해상도를 감소시킨다. 이러한 해상도 감소는 이미지 분류(Image Classification)에는 유용하지만, 세그멘테이션(Segmentation), 위치 추정(Localization), 정밀한 경계 추정(Boundary Estimation)에 필요한 중요한 공간적 세부 정보를 제거할 수 있다.

팽창 합성곱은 개별 이미지 픽셀에 대해 예측을 수행해야 하는 시맨틱 세그멘테이션(Semantic Segmentation)에서 특히 유용하다. DeepLab과 같은 아키텍처는 공간적으로 밀집된 특징 표현(Dense Feature Representation)을 유지하면서 문맥 정보를 포착하기 위해 아트러스 합성곱(Atrous Convolution)을 활용한다. 이를 통해 세그멘테이션 네트워크는 주변 환경과 더 넓은 의미적 관계를 고려하여 국소적인 외형이 유사한 객체를 구분할 수 있다.

아트러스 공간 피라미드 풀링(Atrous Spatial Pyramid Pooling, ASPP)은 서로 다른 팽창률을 사용하는 여러 병렬 합성곱 분기를 통해 특징 맵을 처리함으로써 팽창 합성곱의 개념을 확장한다. 각 분기는 서로 다른 공간적 스케일(Spatial Scale)의 정보를 추출한다. 이후 생성된 표현들을 결합하여 복잡한 시각 환경에서 크기, 구조적 특성, 문맥적 의존성이 다양한 객체를 더욱 효과적으로 인식한다.

장점에도 불구하고 팽창 합성곱에는 그리딩 효과(Gridding Effect)라는 잠재적인 한계가 존재한다. 연속된 여러 팽창 합성곱 계층에서 서로 호환되는 희소 샘플링 패턴(Sparse Sampling Pattern)을 반복적으로 사용하면 특정 입력 위치가 충분히 표현되지 않을 수 있다. 이로 인해 공간 특징 추출 과정에서 불연속성이 발생하고 작은 객체, 좁은 경계, 미세한 텍스처, 미묘한 구조적 변화에 대한 민감도가 감소할 수 있다.

하이브리드 팽창 합성곱(Hybrid Dilated Convolution)은 연속된 계층에서 서로 다른 팽창률을 조합하여 그리딩 효과를 해결한다. 신중하게 선택된 팽창 패턴은 공간적 커버리지를 개선하고 반복적인 샘플링 간격의 문제를 줄인다. 팽창 계층 사이에 일반 합성곱을 통합하여 국소적인 연속성을 유지할 수도 있다. 결과적으로 여러 공간적 스케일에 걸쳐 세부적인 주변 정보와 광범위한 문맥적 이해 사이의 균형을 확보할 수 있다.

변형 합성곱(Deformable Convolution)은 공간 특징 추출을 개선하기 위해 다른 접근 방식을 도입한다. 미리 정의된 팽창률에 따라 고정된 샘플링 격자를 확장하는 대신, 입력 특징 맵에 따라 샘플링 위치를 동적으로 변경할 수 있다. 이러한 공간적 조정을 통해 합성곱 필터는 불규칙한 객체, 기하학적 변환(Geometric Transformation), 시각적 특징의 공간적 배열 변화에 적응할 수 있다.

일반 합성곱(Standard Convolution)에서는 각 출력 위치를 기준으로 커널의 샘플링 위치가 고정되어 있다. 변형 합성곱은 이러한 위치를 변경하는 학습 가능한 공간 오프셋(Spatial Offset)을 도입한다. 일반적으로 추가적인 합성곱 분기(Convolutional Branch)가 입력 특징으로부터 오프셋을 예측한다. 이를 통해 네트워크는 미리 정의된 직사각형 영역에만 의존하지 않고 관련 정보를 샘플링해야 하는 위치를 학습할 수 있다.

3×3 변형 합성곱 커널에서는 9개의 샘플링 위치에 대해 각각 수평 및 수직 오프셋이 지정된다. 따라서 기본 오프셋 예측 분기(Offset Prediction Branch)는 하나의 변형 그룹(Deformable Group)에 대해 각 출력 위치마다 18개의 오프셋 값을 생성한다. 이러한 값은 기존의 샘플링 좌표를 동적으로 변경하여 합성곱 연산이 대상 작업과 관련된 공간 영역에 집중하도록 한다.

예측된 오프셋은 연속적인 수치이므로 변형 합성곱은 정수형 특징 맵 좌표에 정확히 일치하지 않는 위치를 샘플링하는 경우가 많다. 이러한 분수 좌표(Fractional Coordinate)의 위치에서 특징 값을 추정하기 위해 일반적으로 쌍선형 보간(Bilinear Interpolation)을 사용한다. 이러한 미분 가능한 샘플링(Differentiable Sampling) 방식은 역전파(Backpropagation) 과정에서 합성곱 가중치뿐만 아니라 예측된 공간 오프셋에도 기울기가 전달되도록 한다.

변형 합성곱 네트워크(Deformable Convolutional Networks, DCN)는 상당한 기하학적 변형이 발생하는 작업에서 CNN의 성능을 향상할 수 있음을 보여준다. 동일한 샘플링 배열을 모든 공간 위치에 적용하는 기존 필터와 달리, 변형 필터는 입력 이미지의 국소적인 내용에 따라 유효 수용 영역(Effective Receptive Field)을 변경할 수 있다. 결과적으로 네트워크는 객체의 기하학적 형태와 공간 구조에 대해 더욱 유연한 표현을 학습한다.

기본적인 변형 합성곱 메커니즘은 이후 변조된 변형 합성곱(Modulated Deformable Convolution)으로 확장되었으며, 일반적으로 DCNv2와 관련된다. 이 방식은 공간 오프셋을 예측하는 것뿐만 아니라 변조 계수(Modulation Coefficient)도 추정한다. 변조 계수는 개별 샘플링 위치의 기여도를 조절한다. 이를 통해 네트워크는 정보를 수집하는 위치와 각 샘플링 특징이 최종 출력 표현에 영향을 미치는 정도를 모두 조정할 수 있다.

이후 DCNv3와 DCNv4를 포함한 변형 합성곱의 발전된 방식들은 효율적인 공간 정보 집계(Spatial Aggregation), 그룹화된 특징 처리(Grouped Feature Processing), 향상된 연산 구현을 추가적으로 연구한다. 이러한 발전은 적응형 합성곱(Adaptive Convolution)이 단순한 기하학적 위치 이동 이상의 개념임을 보여준다. 실제 성능은 샘플링된 정보에 가중치를 부여하는 방법, 채널 간 정보를 구성하는 방식, 최신 컴퓨팅 하드웨어에서 효율적으로 처리하는 능력에도 영향을 받는다.

팽창 합성곱과 변형 합성곱의 근본적인 차이는 샘플링 기하 구조(Sampling Geometry)에 있다. 팽창 합성곱은 사전에 정의된 팽창률에 따라 고정되지만 확장된 샘플링 패턴을 사용한다. 반면 변형 합성곱은 입력에 따라 달라지는 샘플링 위치를 예측한다. 전자는 주로 문맥적 커버리지(Contextual Coverage)를 개선하고, 후자는 주로 기하학적 적응성과 공간적 정렬(Spatial Alignment)을 개선한다.

이 두 가지 합성곱 메커니즘은 상호 배타적이지 않다. 변형 합성곱은 팽창된 기본 샘플링 격자를 사용하고, 학습된 오프셋을 통해 각 위치를 추가적으로 조정할 수 있다. CNN 아키텍처에서는 문맥 특징 추출 단계에 팽창 합성곱을 적용하고, 위치 정밀도가 중요한 단계에 변형 합성곱을 적용할 수도 있다. 이러한 조합은 공간 표현을 개선하기 위한 상호 보완적인 메커니즘을 제공한다.

연산 관점에서 팽창 합성곱은 입력 채널, 출력 채널, 커널 크기, 출력 해상도가 동일하다면 일반 합성곱과 동일한 수의 커널 파라미터와 이론적 연산량을 유지한다. 그러나 공격적인 다운샘플링을 수행하는 아키텍처와 비교하면 더 높은 해상도의 특징 맵을 유지하기 때문에 전체 네트워크의 연산량과 메모리 사용량이 증가할 수 있다.

변형 합성곱은 오프셋 예측, 좌표 변환, 보간, 불규칙한 특징 샘플링이 필요하므로 일반적으로 추가적인 연산 오버헤드(Computational Overhead)가 발생한다. 변조 방식에서는 변조 계수를 추정하고 적용하는 연산도 추가된다. 이러한 연산은 추론 지연 시간(Inference Latency)과 메모리 접근 비용을 증가시킬 수 있으며, 특히 규칙적인 합성곱 연산에 최적화된 하드웨어 가속기에서 그 영향이 커질 수 있다.

객체 탐지(Object Detection)에서 변형 합성곱은 다양한 종횡비(Aspect Ratio), 방향, 자세, 구조적 형태를 가진 객체에 대한 특징 정렬(Feature Alignment)을 개선할 수 있다. 기존의 직사각형 샘플링 영역은 상당한 배경 정보를 포함하면서 중요한 객체 구성 요소를 충분히 포착하지 못할 수 있다. 적응형 샘플링(Adaptive Sampling)을 통해 네트워크는 더욱 관련성 높은 공간 표현을 학습하고, 분류 신뢰도(Classification Confidence)와 바운딩 박스 위치 추정(Bounding Box Localization) 정확도를 향상할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)은 두 가지 합성곱 기법 모두에 실용적인 적용 분야를 제공한다. 팽창 합성곱은 제조 표면 전반에 걸친 광범위한 문맥적 관계를 포착하여 대형 결함과 분산된 텍스처 이상을 인식하는 데 활용될 수 있다. 변형 합성곱은 불규칙한 긁힘, 곡선 형태의 균열, 변형된 부품, 제조 또는 운송 과정에서 형태가 달라지는 제품에 적응할 수 있다.

로보틱스와 피지컬 AI(Physical AI) 시스템에서 시각적 관측에는 원근 변환(Perspective Transformation), 부분적인 가림(Partial Occlusion), 객체 방향의 변화, 비강체 구조(Nonrigid Structure)가 빈번하게 포함된다. 팽창 합성곱은 더 넓은 공간 영역의 정보를 반영하여 문맥적인 장면 이해(Contextual Scene Understanding)를 지원한다. 변형 합성곱은 객체의 기하학적 형태와 환경 조건의 변화에 맞춰 샘플링 위치를 조정함으로써 적응형 인식(Adaptive Perception)을 지원한다.

변형 합성곱 네트워크를 학습할 때는 오프셋 초기화(Offset Initialization)와 최적화 안정성(Optimization Stability)을 신중하게 고려해야 한다. 오프셋 예측 분기는 일반적으로 초기 오프셋이 0이 되도록 초기화한다. 이를 통해 네트워크는 기존의 일반 합성곱과 동일한 샘플링 위치에서 학습을 시작할 수 있다. 학습이 진행되면서 작업별 기울기(Task-Specific Gradient)에 따라 해당 위치가 점진적으로 변경된다. 오프셋 크기와 샘플링 동작을 모니터링하면 불안정하거나 효과적이지 않은 적응을 식별하는 데 도움이 된다.

팽창 합성곱과 변형 합성곱 아키텍처를 평가할 때는 일반 합성곱을 기준으로 통제된 실험을 수행해야 한다. 관련 측정 지표에는 분류 정확도(Classification Accuracy), 평균 정밀도 평균(Mean Average Precision, mAP), 평균 교집합 대비 합집합(Mean Intersection over Union, mIoU), 경계 정확도(Boundary Accuracy), 추론 지연 시간, 메모리 사용량이 포함된다. 제거 실험(Ablation Study)을 통해 성능 개선이 확장된 문맥 정보, 적응형 샘플링 또는 추가적인 모델 용량 중 어떤 요소에서 비롯되었는지 확인할 수 있다.

임베디드 시스템과 엣지 AI 플랫폼에 배포할 때는 연산자 호환성과 하드웨어 가속을 특히 주의해야 한다. 팽창 합성곱은 딥러닝 프레임워크와 추론 엔진에서 폭넓게 지원되지만 실제 실행 효율은 구현 환경에 따라 달라진다. 변형 합성곱은 특수 연산자, 사용자 정의 GPU 커널(Custom GPU Kernel), 추론 엔진 플러그인이 필요할 수 있다. 따라서 모델 내보내기(Model Export)와 수치적 일관성(Numerical Consistency)을 실제 대상 하드웨어에서 검증해야 한다.

궁극적으로 팽창 합성곱과 변형 합성곱은 기존 CNN의 공간 정보 처리 방식을 확장하는 두 가지 중요한 기술이다. 팽창 합성곱은 구조화된 희소 샘플링(Structured Sparse Sampling)을 통해 문맥적 인식 범위를 확장하고, 변형 합성곱은 적응형 샘플링을 통해 학습 가능한 기하학적 유연성을 도입한다. 이러한 기법을 적절하게 통합하면 정확도, 연산 효율성, 배포 요구사항 사이의 균형을 유지하면서 더욱 표현력 있는 공간 특징을 학습할 수 있다.

## 15.01 Attention in CNNs

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

Attention mechanisms in convolutional neural networks (CNNs) improve feature representation by allowing networks to emphasize the most relevant information while reducing the influence of less informative features. Conventional convolution processes local spatial regions using shared filters, treating feature contributions according to learned kernel weights. Although this approach is effective for extracting hierarchical visual patterns, it does not explicitly provide an adaptive mechanism for determining which channels, spatial locations, or feature relationships deserve greater importance.

The fundamental idea of attention is to assign different importance weights to different components of a feature representation. Instead of processing every feature with equal emphasis, an attention module estimates relevance from the input and uses the resulting weights to recalibrate feature responses. This enables a CNN to focus on meaningful visual information, such as object boundaries, distinctive textures, important regions, and task-specific patterns, while suppressing irrelevant background responses.

Attention in CNNs is generally implemented through lightweight modules that can be integrated into existing convolutional architectures. These modules receive intermediate feature maps, calculate attention weights, and modify the original feature representations through element-wise multiplication or other feature fusion operations. Because attention modules can be inserted between convolutional blocks, they improve feature selection without requiring a complete redesign of the underlying network architecture.

A convolutional feature map typically contains information distributed across spatial dimensions and channels. The channel dimension represents different learned feature detectors, while the spatial dimensions describe where those features occur in the image. Attention mechanisms can therefore operate along different dimensions. Channel attention identifies which feature channels are important, spatial attention determines which image locations deserve emphasis, and combined attention integrates both forms of information.

Channel attention focuses on selecting the most informative feature channels. Different channels may represent edges, textures, colors, object parts, or higher-level semantic concepts. However, their relevance can vary depending on the input image and recognition task. Channel attention estimates the importance of each channel from the feature map and generates corresponding weights that amplify useful responses while reducing less relevant activations.

A common approach to channel attention uses global average pooling to summarize each feature channel into a single numerical value. The resulting channel descriptors represent the average activation strength across the spatial dimensions. A small neural network then processes these descriptors to estimate channel importance. The resulting weights are passed through a sigmoid activation function and applied to the original feature map.

Global average pooling provides a compact representation of the spatial distribution of feature activations, reducing the computational requirements of channel attention. However, average pooling alone may not fully capture strong local responses or distinctive activation patterns. Some attention architectures therefore combine global average pooling with global max pooling to incorporate complementary information about average feature strength and maximum activation intensity.

The Squeeze-and-Excitation (SE) block is one of the most influential channel attention mechanisms. It introduces three conceptual operations: squeeze, excitation, and scale. The squeeze operation summarizes spatial information using global average pooling. The excitation operation uses fully connected layers and nonlinear transformations to learn channel dependencies. The scale operation multiplies the original feature channels by their corresponding attention weights.

The SE block typically uses a reduction ratio to decrease the dimensionality of its intermediate fully connected representation. For example, if the input contains 256 channels and the reduction ratio is 16, the intermediate representation contains 16 units before being expanded back to 256 channel weights. This bottleneck reduces additional parameters and computational overhead while retaining the ability to model relationships between channels.

SE attention is useful because the importance of visual features depends on the input content. A feature channel that is highly informative for one image may be less relevant for another. By dynamically recalibrating channel responses, SE blocks allow the same convolutional backbone to adapt its feature emphasis to different objects, environments, and recognition requirements.

The Convolutional Block Attention Module (CBAM) extends channel attention by combining channel and spatial attention sequentially. Its channel attention module first estimates the importance of different feature channels. The spatial attention module then identifies important positions within the recalibrated feature map. This sequential process enables the network to determine both what information is important and where that information is located.

CBAM commonly generates channel descriptors using both global average pooling and global max pooling. These descriptors are processed through a shared multilayer perceptron, and their outputs are combined to produce channel attention weights. The resulting feature map is subsequently processed by spatial attention, which aggregates channel information using average and maximum operations before applying a convolutional layer and sigmoid activation.

Spatial attention focuses on identifying important locations within a feature map. Unlike channel attention, which determines which feature detectors should receive greater emphasis, spatial attention determines which regions contain useful visual information. This is particularly important when objects occupy only a small portion of an image or when relevant structures appear against complex backgrounds.

A typical spatial attention module first aggregates channel information at each spatial location. Average pooling and maximum pooling across channels produce two spatial descriptors. These descriptors are concatenated and processed through a convolutional filter to generate a spatial attention map. A sigmoid function converts the resulting values into weights that are applied to the original feature representation.

Channel and spatial attention address complementary aspects of feature selection. Channel attention emphasizes semantically useful feature detectors, while spatial attention highlights relevant image regions. Their combination can improve the representation of small objects, complex structures, and visually ambiguous patterns. However, the effectiveness of sequential attention depends on the characteristics of the task and the quality of the intermediate feature representations.

Efficient Channel Attention (ECA) provides a lightweight alternative to conventional channel attention. Instead of using dimensionality reduction through fully connected layers, ECA applies a one-dimensional convolution across the channel descriptor. This operation enables local cross-channel interaction with a small number of additional parameters. It reduces computational overhead while maintaining adaptive channel recalibration.

Coordinate Attention introduces spatial information into channel attention by encoding positional relationships along horizontal and vertical directions separately. Instead of compressing the entire spatial representation into a single global descriptor, it preserves directional information through separate one-dimensional pooling operations. This allows the network to capture long-range dependencies while maintaining information about the locations of relevant visual structures.

Coordinate Attention is particularly useful for mobile and edge vision applications because it provides positional awareness with relatively low computational overhead. It can improve feature representation for tasks involving elongated structures, object localization, and directional patterns. Its integration into efficient CNN architectures demonstrates how attention mechanisms can enhance spatial understanding without introducing the full computational cost of more complex attention operations.

Non-local attention provides a more explicit mechanism for modeling long-range relationships across spatial positions. Conventional convolution primarily aggregates information from local neighborhoods, meaning that distant image regions generally interact through multiple intermediate layers. Non-local operations allow each position to directly consider information from other positions when generating its updated representation.

A typical non-local block computes relationships between feature positions using similarity functions. These relationships determine how information from different spatial locations is aggregated. The resulting contextual representation is transformed and combined with the original feature map, often through a residual connection. This allows the network to incorporate global contextual information while preserving its existing local feature representation.

Self-attention provides another approach to modeling relationships between visual features. It generates query, key, and value representations from the input features. Similarities between queries and keys determine attention weights, which are then used to combine value representations. Unlike conventional convolution, self-attention can establish direct interactions between spatial positions regardless of their physical distance within the feature map.

Although self-attention is strongly associated with transformer architectures, it can also be integrated into CNN-based systems. Convolutional feature extraction and self-attention provide complementary capabilities. Convolution captures local spatial patterns through structured filters, while self-attention models relationships across broader spatial regions. Hybrid architectures combine these operations to improve both local feature extraction and global contextual reasoning.

Attention mechanisms can be incorporated at different stages of a CNN. Early-stage attention can emphasize basic visual patterns such as edges, corners, and local textures. Intermediate attention can improve the representation of object parts and structural relationships. Deeper attention can emphasize semantic features that distinguish object categories or task-specific visual concepts.

The placement of attention modules affects both computational cost and model performance. Adding attention to every convolutional block may improve feature selection but can introduce unnecessary parameters, memory consumption, and inference latency. In practical architectures, attention is often inserted into selected stages where feature recalibration provides meaningful improvements relative to its additional computational requirements.

Residual networks provide a convenient architecture for integrating attention mechanisms. An attention module can be placed within a residual block or applied to the output of a residual transformation. The residual connection helps preserve the original feature information while attention recalibrates the transformed representation. This arrangement supports stable optimization and allows attention to improve feature selection without completely replacing conventional convolutional processing.

Attention can also be integrated into feature pyramid architectures used for object detection and segmentation. Different pyramid levels represent visual information at different resolutions and semantic depths. Applying attention to these feature representations can improve the selection and fusion of relevant information across scales. This is particularly useful when detecting objects with substantially different sizes or segmenting complex scenes containing multiple overlapping structures.

In object detection, attention mechanisms can improve the distinction between foreground objects and background regions. Channel attention can emphasize feature detectors associated with object appearance, while spatial attention can highlight candidate object locations. These mechanisms may improve classification confidence and localization quality, especially in crowded environments, cluttered scenes, and images containing small objects.

In semantic segmentation, attention helps preserve relevant contextual information while identifying spatially important regions. Channel attention can emphasize semantic categories, whereas spatial attention can improve the localization of boundaries and object regions. Attention-based feature fusion is also useful when combining high-resolution spatial information with lower-resolution semantic representations.

Industrial computer vision provides additional applications for attention-enhanced CNNs. In manufacturing inspection, relevant defects may occupy only a small fraction of an image, while most pixels represent normal product surfaces. Spatial attention can help emphasize suspicious regions, and channel attention can strengthen feature detectors associated with scratches, cracks, contamination, or surface irregularities.

In robotic perception, attention mechanisms can support the identification of relevant objects and environmental structures under changing visual conditions. A robot may need to distinguish manipulable objects from background clutter, recognize obstacles, or identify specific structural features during navigation. Attention-enhanced CNNs can improve the representation of task-relevant visual information, although reliable perception still depends on appropriate training data and robust system-level validation.

Attention mechanisms also introduce potential limitations. Additional operations increase computational requirements, and the resulting performance improvement may vary across datasets and tasks. An attention module can amplify irrelevant features if its learned weights are inaccurate. Therefore, attention should not be interpreted as a guarantee of better recognition or as an automatic solution to insufficient training data, poor labeling, or domain shifts.

The interpretability of attention weights also requires careful consideration. Attention maps provide information about which channels or spatial positions receive greater numerical emphasis, but they do not necessarily explain the complete reasoning process of a neural network. High attention values should not automatically be interpreted as causal explanations of a prediction. Additional interpretability methods, such as Grad-CAM, occlusion sensitivity, and feature attribution analysis, can provide complementary evidence.

Training attention-enhanced CNNs generally follows the same optimization principles as conventional convolutional networks. Attention parameters are learned through backpropagation together with the backbone parameters. Appropriate learning rates, normalization, regularization, and data augmentation remain important. When attention modules are added to pretrained architectures, careful fine-tuning can help preserve useful pretrained representations while allowing the network to adapt its feature selection behavior.

Evaluation should compare attention-enhanced models with equivalent baseline architectures under consistent experimental conditions. Relevant metrics depend on the target application and may include classification accuracy, precision, recall, mean average precision, mean Intersection over Union, and boundary accuracy. Computational measurements should include parameter count, floating-point operations, memory consumption, and inference latency.

Ablation studies are particularly important when evaluating attention mechanisms. Researchers should examine whether channel attention, spatial attention, or their combination produces meaningful improvements. They should also compare alternative attention modules and insertion locations. These experiments help distinguish the contribution of attention from improvements caused by additional parameters or changes in network depth and computational capacity.

Deployment on edge AI systems requires balancing attention effectiveness with hardware limitations. Lightweight mechanisms such as SE, ECA, and Coordinate Attention are often attractive because they introduce relatively modest computational overhead. More complex non-local and self-attention operations may require additional memory and processing resources. Actual deployment performance should therefore be measured on the target device rather than estimated exclusively from theoretical operation counts.

Ultimately, attention mechanisms extend conventional CNNs by introducing adaptive feature selection across channels, spatial locations, and long-range relationships. Channel attention determines which learned features are important, spatial attention identifies where relevant information is located, and self-attention models relationships between distant positions. Their integration with convolutional architectures improves the flexibility of visual representation and provides a foundation for more context-aware image classification, object detection, segmentation, industrial inspection, and robotic perception systems.

주의 메커니즘(Attention Mechanism)은 가장 관련성이 높은 정보에 집중하고 정보성이 낮은 특징의 영향을 줄임으로써 합성곱 신경망(Convolutional Neural Network, CNN)의 특징 표현(Feature Representation)을 개선한다. 기존 합성곱은 공유 필터(Shared Filter)를 사용하여 국소적인 공간 영역을 처리하며, 학습된 커널 가중치(Kernel Weight)에 따라 특징 기여도를 반영한다. 이러한 방식은 계층적인 시각적 패턴(Hierarchical Visual Pattern)을 추출하는 데 효과적이지만, 어떤 채널, 공간 위치 또는 특징 간 관계가 더 중요한지 판단하는 적응형 메커니즘을 명시적으로 제공하지는 않는다.

주의 메커니즘의 기본 개념은 특징 표현의 각 구성 요소에 서로 다른 중요도 가중치(Importance Weight)를 부여하는 것이다. 모든 특징을 동일한 비중으로 처리하는 대신, 네트워크는 입력으로부터 관련성을 추정하고 그 결과로 얻은 가중치를 사용하여 특징 응답(Feature Response)을 재조정한다. 이를 통해 CNN은 객체 경계, 구별되는 텍스처, 중요한 영역, 작업별 패턴과 같은 의미 있는 시각 정보에 집중하면서 관련성이 낮은 배경 응답을 억제할 수 있다.

CNN에서 주의 메커니즘은 일반적으로 기존 합성곱 아키텍처에 통합할 수 있는 경량 모듈(Lightweight Module) 형태로 구현된다. 이러한 모듈은 중간 특징 맵(Intermediate Feature Map)을 입력으로 받아 주의 가중치(Attention Weight)를 계산하고, 요소별 곱셈(Element-wise Multiplication) 또는 다른 특징 융합 연산(Feature Fusion Operation)을 통해 원래 특징 표현을 수정한다. 주의 모듈은 합성곱 블록 사이에 삽입할 수 있으므로, 기본 네트워크 아키텍처를 완전히 재설계하지 않고도 특징 선택 능력을 향상할 수 있다.

합성곱 특징 맵(Convolutional Feature Map)은 일반적으로 공간 차원(Spatial Dimension)과 채널(Channel)에 분산된 정보를 포함한다. 채널 차원은 서로 다른 학습된 특징 검출기(Feature Detector)를 나타내며, 공간 차원은 해당 특징이 이미지의 어느 위치에 존재하는지를 나타낸다. 따라서 주의 메커니즘은 서로 다른 차원에서 작동할 수 있다. 채널 주의(Channel Attention)는 중요한 특징 채널을 식별하고, 공간 주의(Spatial Attention)는 강조해야 할 이미지 위치를 결정하며, 결합 주의(Combined Attention)는 두 가지 형태의 정보를 통합한다.

채널 주의(Channel Attention)는 가장 정보성이 높은 특징 채널을 선택하는 데 집중한다. 서로 다른 채널은 에지, 텍스처, 색상, 객체의 부분, 고수준 의미 개념을 표현할 수 있다. 그러나 입력 이미지와 인식 작업에 따라 각 채널의 관련성은 달라질 수 있다. 채널 주의는 특징 맵으로부터 각 채널의 중요도를 추정하고, 이에 대응하는 가중치를 생성하여 유용한 응답을 증폭하는 동시에 관련성이 낮은 활성화(Activation)를 감소시킨다.

채널 주의의 일반적인 접근 방식은 전역 평균 풀링(Global Average Pooling)을 사용하여 각 특징 채널을 하나의 수치 값으로 요약하는 것이다. 이렇게 생성된 채널 기술자(Channel Descriptor)는 공간 차원 전체에 걸친 평균 활성화 강도를 나타낸다. 이후 작은 신경망이 이러한 기술자를 처리하여 채널 중요도를 추정한다. 최종 가중치는 시그모이드 활성화 함수(Sigmoid Activation Function)를 통과한 후 원래 특징 맵에 적용된다.

전역 평균 풀링은 특징 활성화의 공간적 분포를 간결하게 표현하므로 채널 주의의 연산 요구량을 줄여준다. 그러나 평균 풀링만으로는 강한 국소 응답이나 구별되는 활성화 패턴을 충분히 포착하지 못할 수 있다. 따라서 일부 주의 아키텍처는 평균 특징 강도와 최대 활성화 강도에 관한 상호 보완적인 정보를 반영하기 위해 전역 평균 풀링과 전역 최대 풀링(Global Max Pooling)을 결합한다.

스퀴즈 앤 익사이테이션(Squeeze-and-Excitation, SE) 블록은 가장 영향력 있는 채널 주의 메커니즘 중 하나이다. 이 블록은 스퀴즈(Squeeze), 익사이테이션(Excitation), 스케일(Scale)이라는 세 가지 개념적 연산을 도입한다. 스퀴즈 연산은 전역 평균 풀링을 사용하여 공간 정보를 요약한다. 익사이테이션 연산은 완전 연결 계층(Fully Connected Layer)과 비선형 변환(Nonlinear Transformation)을 사용하여 채널 간 의존성을 학습한다. 스케일 연산은 원래 특징 채널에 각각 대응하는 주의 가중치를 곱한다.

SE 블록은 일반적으로 중간 완전 연결 표현의 차원을 줄이기 위해 감소 비율(Reduction Ratio)을 사용한다. 예를 들어 입력에 256개의 채널이 있고 감소 비율이 16이라면, 중간 표현은 256개의 채널 가중치로 다시 확장되기 전에 16개의 유닛으로 구성된다. 이러한 병목 구조(Bottleneck)는 채널 간 관계를 모델링하는 능력을 유지하면서 추가 파라미터와 연산 오버헤드를 줄여준다.

SE 주의 메커니즘이 유용한 이유는 입력 내용에 따라 시각적 특징의 중요도가 달라지기 때문이다. 하나의 이미지에서 정보성이 높은 특징 채널이 다른 이미지에서는 상대적으로 중요하지 않을 수 있다. SE 블록은 채널 응답을 동적으로 재조정함으로써 동일한 합성곱 백본(Convolutional Backbone)이 서로 다른 객체, 환경, 인식 요구사항에 맞춰 특징 강조 방식을 조정할 수 있도록 한다.

합성곱 블록 주의 모듈(Convolutional Block Attention Module, CBAM)은 채널 주의와 공간 주의를 순차적으로 결합하여 채널 주의를 확장한다. 채널 주의 모듈은 먼저 서로 다른 특징 채널의 중요도를 추정한다. 이후 공간 주의 모듈은 재조정된 특징 맵 내부에서 중요한 위치를 식별한다. 이러한 순차적 처리 과정을 통해 네트워크는 어떤 정보가 중요한지와 해당 정보가 어디에 위치하는지를 모두 판단할 수 있다.

CBAM은 일반적으로 전역 평균 풀링과 전역 최대 풀링을 모두 사용하여 채널 기술자를 생성한다. 이러한 기술자는 공유 다층 퍼셉트론(Shared Multilayer Perceptron)을 통해 처리되고, 출력값이 결합되어 채널 주의 가중치를 생성한다. 이후 생성된 특징 맵은 공간 주의 모듈에서 처리된다. 이 과정에서는 채널 정보를 평균 연산과 최댓값 연산으로 집계한 다음, 합성곱 계층과 시그모이드 활성화 함수를 적용한다.

공간 주의(Spatial Attention)는 특징 맵 내부에서 중요한 위치를 식별하는 데 집중한다. 서로 다른 특징 검출기에 더 높은 비중을 부여하는 채널 주의와 달리, 공간 주의는 어떤 영역에 유용한 시각 정보가 포함되어 있는지를 결정한다. 이는 객체가 이미지의 작은 부분만 차지하거나 관련 구조가 복잡한 배경 위에 나타나는 경우에 특히 중요하다.

일반적인 공간 주의 모듈은 먼저 각 공간 위치에서 채널 정보를 집계한다. 채널 전체에 대한 평균 풀링과 최대 풀링을 수행하여 두 개의 공간 기술자(Spatial Descriptor)를 생성한다. 이 기술자들을 연결한 후 합성곱 필터로 처리하여 공간 주의 맵(Spatial Attention Map)을 생성한다. 시그모이드 함수는 생성된 값을 가중치로 변환하며, 해당 가중치는 원래 특징 표현에 적용된다.

채널 주의와 공간 주의는 특징 선택의 상호 보완적인 측면을 다룬다. 채널 주의는 의미적으로 유용한 특징 검출기를 강조하고, 공간 주의는 관련성이 높은 이미지 영역을 강조한다. 두 가지를 결합하면 작은 객체, 복잡한 구조, 시각적으로 모호한 패턴의 표현을 개선할 수 있다. 그러나 순차적 주의의 효과는 작업의 특성과 중간 특징 표현의 품질에 따라 달라진다.

효율적인 채널 주의(Efficient Channel Attention, ECA)는 기존 채널 주의에 대한 경량 대안을 제공한다. 완전 연결 계층을 통해 차원을 축소하는 대신, ECA는 채널 기술자에 1차원 합성곱(1D Convolution)을 적용한다. 이 연산은 적은 수의 추가 파라미터로 국소적인 채널 간 상호작용(Local Cross-Channel Interaction)을 가능하게 한다. 이를 통해 적응형 채널 재조정(Adaptive Channel Recalibration)을 유지하면서 연산 오버헤드를 줄인다.

좌표 주의(Coordinate Attention)는 수평 및 수직 방향의 위치 관계를 별도로 인코딩하여 채널 주의에 공간 정보를 도입한다. 전체 공간 표현을 하나의 전역 기술자로 압축하는 대신, 별도의 1차원 풀링 연산을 통해 방향 정보를 보존한다. 이를 통해 네트워크는 관련 시각 구조의 위치 정보를 유지하면서 장거리 의존성(Long-Range Dependency)을 포착할 수 있다.

좌표 주의는 상대적으로 낮은 연산 오버헤드로 위치 인식 능력을 제공하기 때문에 모바일 및 엣지 비전(Edge Vision) 애플리케이션에 특히 유용하다. 길게 이어지는 구조, 객체 위치 추정, 방향성 패턴과 관련된 작업에서 특징 표현을 개선할 수 있다. 효율적인 CNN 아키텍처에 통합된 좌표 주의는 복잡한 주의 연산의 전체 연산 비용을 발생시키지 않으면서 공간적 이해를 향상할 수 있음을 보여준다.

논로컬 주의(Non-local Attention)는 공간 위치 간 장거리 관계를 모델링하기 위한 보다 명시적인 메커니즘을 제공한다. 기존 합성곱은 주로 국소적인 이웃 영역에서 정보를 집계하므로, 멀리 떨어진 이미지 영역은 일반적으로 여러 중간 계층을 거쳐야 상호작용할 수 있다. 논로컬 연산은 각 위치가 자신의 표현을 갱신할 때 다른 공간 위치의 정보를 직접 고려할 수 있도록 한다.

일반적인 논로컬 블록은 특징 위치 간 유사도 함수를 사용하여 관계를 계산한다. 이러한 관계는 서로 다른 공간 위치의 정보가 어떻게 집계되는지를 결정한다. 생성된 문맥 표현(Contextual Representation)은 변환된 후 잔차 연결(Residual Connection)을 통해 원래 특징 맵과 결합되는 경우가 많다. 이를 통해 네트워크는 기존의 국소 특징 표현을 보존하면서 전역 문맥 정보를 통합할 수 있다.

셀프 어텐션(Self-Attention)은 시각적 특징 간 관계를 모델링하는 또 다른 접근 방식이다. 셀프 어텐션은 입력 특징으로부터 쿼리(Query), 키(Key), 값(Value) 표현을 생성한다. 쿼리와 키 사이의 유사도는 주의 가중치를 결정하며, 이 가중치는 값 표현을 결합하는 데 사용된다. 기존 합성곱과 달리 셀프 어텐션은 특징 맵 내부의 물리적 거리에 관계없이 서로 다른 공간 위치 간 직접적인 상호작용을 형성할 수 있다.

셀프 어텐션은 트랜스포머(Transformer) 아키텍처와 밀접하게 관련되어 있지만 CNN 기반 시스템에도 통합할 수 있다. 합성곱 특징 추출과 셀프 어텐션은 상호 보완적인 기능을 제공한다. 합성곱은 구조화된 필터를 통해 국소적인 공간 패턴을 포착하고, 셀프 어텐션은 더 넓은 공간 영역에 걸친 관계를 모델링한다. 하이브리드 아키텍처(Hybrid Architecture)는 이러한 연산을 결합하여 국소적인 특징 추출과 전역적인 문맥 추론(Global Contextual Reasoning)을 모두 개선한다.

주의 메커니즘은 CNN의 다양한 단계에 통합할 수 있다. 초기 단계의 주의는 에지, 모서리, 국소 텍스처와 같은 기본적인 시각 패턴을 강조할 수 있다. 중간 단계의 주의는 객체의 부분과 구조적 관계에 대한 표현을 개선할 수 있다. 더 깊은 단계의 주의는 객체 범주나 작업별 시각 개념을 구분하는 의미적 특징(Semantic Feature)을 강조할 수 있다.

주의 모듈의 배치 위치는 연산 비용과 모델 성능 모두에 영향을 미친다. 모든 합성곱 블록에 주의를 추가하면 특징 선택 능력이 향상될 수 있지만 불필요한 파라미터, 메모리 사용량, 추론 지연 시간이 발생할 수 있다. 실제 아키텍처에서는 추가적인 연산 요구량과 비교하여 특징 재조정이 의미 있는 개선을 제공하는 특정 단계에 주의를 삽입하는 경우가 많다.

잔차 네트워크(Residual Network)는 주의 메커니즘을 통합하기에 적합한 아키텍처를 제공한다. 주의 모듈은 잔차 블록(Residual Block) 내부에 배치하거나 잔차 변환(Residual Transformation)의 출력에 적용할 수 있다. 잔차 연결은 원래 특징 정보를 보존하면서 주의 메커니즘이 변환된 표현을 재조정하도록 지원한다. 이러한 구조는 안정적인 최적화를 지원하고 기존 합성곱 처리를 완전히 대체하지 않으면서 특징 선택을 개선할 수 있도록 한다.

주의 메커니즘은 객체 탐지와 세그멘테이션에 사용되는 특징 피라미드 아키텍처(Feature Pyramid Architecture)에도 통합할 수 있다. 서로 다른 피라미드 수준은 해상도와 의미적 깊이가 서로 다른 시각 정보를 표현한다. 이러한 특징 표현에 주의를 적용하면 여러 스케일에 걸친 관련 정보의 선택과 융합을 개선할 수 있다. 이는 크기가 크게 다른 객체를 탐지하거나 여러 구조가 중첩된 복잡한 장면을 세그멘테이션할 때 특히 유용하다.

객체 탐지(Object Detection)에서 주의 메커니즘은 전경 객체와 배경 영역을 구분하는 능력을 개선할 수 있다. 채널 주의는 객체 외형과 관련된 특징 검출기를 강조하고, 공간 주의는 후보 객체 위치를 강조할 수 있다. 이러한 메커니즘은 특히 객체가 밀집된 환경, 복잡한 장면, 작은 객체가 포함된 이미지에서 분류 신뢰도와 위치 추정 품질을 개선할 수 있다.

시맨틱 세그멘테이션(Semantic Segmentation)에서 주의 메커니즘은 공간적으로 중요한 영역을 식별하면서 관련 문맥 정보를 보존하는 데 도움을 준다. 채널 주의는 의미적 범주를 강조할 수 있으며, 공간 주의는 경계와 객체 영역의 위치 추정을 개선할 수 있다. 고해상도 공간 정보와 저해상도 의미 표현을 결합할 때도 주의 기반 특징 융합(Attention-based Feature Fusion)이 유용하다.

산업용 컴퓨터 비전(Industrial Computer Vision)은 주의 메커니즘이 적용된 CNN의 추가적인 활용 분야를 제공한다. 제조 검사(Manufacturing Inspection)에서는 관련 결함이 이미지의 매우 작은 부분만 차지하고 대부분의 픽셀은 정상적인 제품 표면을 나타낼 수 있다. 공간 주의는 의심스러운 영역을 강조하고, 채널 주의는 긁힘, 균열, 오염, 표면 불규칙성과 관련된 특징 검출기를 강화할 수 있다.

로봇 인식(Robotic Perception)에서 주의 메커니즘은 변화하는 시각적 조건에서도 관련 객체와 환경 구조를 식별하는 데 도움을 줄 수 있다. 로봇은 배경의 복잡한 요소로부터 조작 가능한 객체를 구분하거나 장애물을 인식하고, 주행 중 특정 구조적 특징을 식별해야 할 수 있다. 주의 기능이 강화된 CNN은 작업과 관련된 시각 정보의 표현을 개선할 수 있지만, 신뢰할 수 있는 인식 성능을 확보하려면 적절한 학습 데이터와 시스템 수준의 강건성 검증이 여전히 필요하다.

주의 메커니즘에는 잠재적인 한계도 존재한다. 추가적인 연산으로 인해 계산 요구량이 증가하며, 성능 개선 정도는 데이터셋과 작업에 따라 달라질 수 있다. 주의 모듈이 부정확한 가중치를 학습하면 관련성이 낮은 특징을 오히려 증폭할 수 있다. 따라서 주의 메커니즘을 더 나은 인식을 보장하는 기술이나 부족한 학습 데이터, 부정확한 라벨링, 도메인 변화(Domain Shift)를 자동으로 해결하는 방법으로 해석해서는 안 된다.

주의 가중치의 해석 가능성(Interpretability) 역시 신중하게 고려해야 한다. 주의 맵(Attention Map)은 어떤 채널이나 공간 위치가 더 높은 수치적 강조를 받는지에 대한 정보를 제공하지만, 신경망의 전체 추론 과정을 반드시 설명하는 것은 아니다. 높은 주의 값이 예측의 인과적 설명(Causal Explanation)을 의미한다고 자동으로 해석해서는 안 된다. Grad-CAM, 가림 민감도(Occlusion Sensitivity), 특징 기여도 분석(Feature Attribution Analysis)과 같은 추가적인 해석 가능성 기법은 상호 보완적인 근거를 제공할 수 있다.

주의 기능이 강화된 CNN의 학습은 일반적으로 기존 합성곱 네트워크와 동일한 최적화 원칙을 따른다. 주의 파라미터는 백프로파게이션(Backpropagation)을 통해 백본 파라미터와 함께 학습된다. 적절한 학습률(Learning Rate), 정규화(Normalization), 규제(Regularization), 데이터 증강(Data Augmentation)은 여전히 중요하다. 사전 학습된 아키텍처(Pretrained Architecture)에 주의 모듈을 추가할 때는 신중한 미세 조정(Fine-Tuning)을 통해 유용한 사전 학습 표현을 보존하면서 네트워크가 특징 선택 방식을 조정하도록 할 수 있다.

평가 과정에서는 일관된 실험 조건에서 주의 기능이 적용된 모델과 동등한 기준 아키텍처(Baseline Architecture)를 비교해야 한다. 관련 평가 지표는 대상 애플리케이션에 따라 달라지며, 분류 정확도(Classification Accuracy), 정밀도(Precision), 재현율(Recall), 평균 정밀도 평균(Mean Average Precision, mAP), 평균 교집합 대비 합집합(Mean Intersection over Union, mIoU), 경계 정확도(Boundary Accuracy) 등이 포함될 수 있다. 연산 관련 측정에는 파라미터 수(Parameter Count), 부동소수점 연산량(Floating-Point Operations), 메모리 사용량, 추론 지연 시간이 포함되어야 한다.

주의 메커니즘을 평가할 때 제거 실험(Ablation Study)은 특히 중요하다. 연구자는 채널 주의, 공간 주의 또는 이들의 조합이 의미 있는 성능 개선을 제공하는지 확인해야 한다. 또한 서로 다른 주의 모듈과 삽입 위치를 비교해야 한다. 이러한 실험은 주의 메커니즘 자체의 기여와 추가 파라미터, 네트워크 깊이 및 연산 용량의 변화로 인한 성능 개선을 구분하는 데 도움을 준다.

엣지 AI 시스템에 배포할 때는 주의 메커니즘의 효과와 하드웨어 제약 사이의 균형을 고려해야 한다. SE, ECA, 좌표 주의(Coordinate Attention)와 같은 경량 메커니즘은 비교적 적은 연산 오버헤드를 추가하기 때문에 유용한 선택이 될 수 있다. 더 복잡한 논로컬 주의와 셀프 어텐션 연산은 추가적인 메모리와 처리 자원을 요구할 수 있다. 따라서 실제 배포 성능은 이론적인 연산량만으로 추정하지 말고 대상 장치에서 직접 측정해야 한다.

궁극적으로 주의 메커니즘은 채널, 공간 위치, 장거리 관계 전반에 걸쳐 적응형 특징 선택(Adaptive Feature Selection)을 도입함으로써 기존 CNN을 확장한다. 채널 주의는 어떤 학습된 특징이 중요한지 결정하고, 공간 주의는 관련 정보가 어디에 위치하는지 식별하며, 셀프 어텐션은 서로 멀리 떨어진 위치 간 관계를 모델링한다. 이러한 메커니즘을 합성곱 아키텍처와 통합하면 시각적 표현의 유연성을 향상할 수 있으며, 문맥 인식 기반의 이미지 분류, 객체 탐지, 세그멘테이션, 산업 검사, 로봇 인식 시스템을 구현하기 위한 기반을 제공한다.

## 15.02 CNN RNN Hybrid Models

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Convolutional Neural Networks (CNNs) and Recurrent Neural Networks (RNNs) are designed to process different types of information. CNNs specialize in extracting spatial features from structured data such as images, while RNNs are designed to model sequential dependencies and temporal relationships. Combining these architectures creates hybrid models that can understand both spatial structures and changes over time. This combination is particularly useful for video analysis, action recognition, medical imaging, robotics, and other applications involving sequential visual information.

A conventional CNN processes an image by applying convolutional filters across spatial dimensions. Through multiple convolutional layers, the network learns hierarchical representations ranging from basic edges and textures to object parts and high-level semantic features. However, a standard CNN generally processes each input independently and does not explicitly maintain information about previous observations. Consequently, it cannot naturally represent temporal relationships between consecutive video frames without additional architectural components.

An RNN addresses this limitation by maintaining a hidden state that carries information from previous time steps. At each time step, the network receives a new input and combines it with the previous hidden state to generate an updated representation. This recurrent mechanism allows the network to learn temporal patterns, sequential dependencies, and changes in observed information. When combined with CNN feature extraction, an RNN can process sequences of visual representations rather than treating every image independently.

The fundamental structure of a CNN-RNN hybrid model consists of a visual feature extraction stage followed by a temporal sequence modeling stage. The CNN first converts each image or video frame into a compact feature representation. These feature vectors are then arranged in chronological order and provided to an RNN. The recurrent network learns how visual information evolves across time and produces a representation suitable for classification, prediction, or other sequence-based tasks.

In video understanding, a video can be represented as a sequence of individual frames sampled at regular or variable intervals. Each frame contains spatial information about objects, backgrounds, and scene structures. However, many important events cannot be recognized from a single frame because their meaning depends on movement and temporal context. A person raising an arm, opening a door, or walking across a room is better understood by analyzing changes across multiple frames.

A CNN extracts spatial features independently from each video frame using shared convolutional weights. This parameter sharing ensures that the same visual feature extraction process is applied throughout the sequence. The resulting feature vectors preserve important information about objects and scene appearance while reducing the dimensionality of the original image. This makes it more practical for the recurrent network to process long visual sequences.

After feature extraction, the sequence of CNN representations becomes the input to an RNN. The network processes the feature vectors in temporal order and updates its hidden state at each time step. Earlier observations can influence later representations through the recurrent connections. As a result, the model can learn temporal patterns such as movement direction, action progression, changes in object states, and relationships between successive visual events.

A basic RNN can be used as the temporal component of a CNN-RNN architecture. However, conventional RNNs can experience vanishing and exploding gradient problems when learning long sequences. During backpropagation through time, gradients may become extremely small or excessively large as they propagate across many recurrent steps. These problems make it difficult to preserve useful information over extended temporal intervals.

Long Short-Term Memory (LSTM) networks address these limitations by introducing a memory cell and gating mechanisms. The input gate controls which new information enters the memory cell, the forget gate determines which existing information should be retained or discarded, and the output gate controls which information becomes part of the hidden representation. These mechanisms allow LSTMs to maintain relevant temporal information over longer sequences.

In a CNN-LSTM architecture, the CNN extracts spatial feature vectors from individual frames, while the LSTM models their temporal dependencies. The memory cell can retain information about earlier visual observations, allowing the network to recognize events whose meaning depends on a sequence of changes. This combination has been widely used in video classification, human activity recognition, medical video analysis, and visual event prediction.

Gated Recurrent Unit (GRU) networks provide another effective temporal modeling mechanism. A GRU uses update and reset gates to regulate the information carried through its hidden state. Unlike an LSTM, it does not maintain a separate memory cell and generally uses fewer gating operations. This simpler structure can reduce parameter requirements and computational overhead while retaining the ability to model temporal dependencies.

CNN-GRU hybrid models are useful when computational efficiency is important or when the available training dataset is relatively limited. They can process visual feature sequences while maintaining temporal context across consecutive observations. The choice between LSTM and GRU depends on sequence complexity, dataset characteristics, model capacity, training stability, and inference requirements. Neither architecture is universally superior for every visual sequence task.

The direction in which an RNN processes information also influences the resulting temporal representation. A unidirectional RNN processes observations from the beginning of a sequence toward its end. This is appropriate for real-time applications in which future frames are unavailable. A bidirectional RNN processes a sequence in both forward and backward directions, allowing each time step to incorporate information from both earlier and later observations.

Bidirectional LSTM and GRU architectures can improve sequence understanding when the complete input sequence is available before prediction. For example, offline video classification can benefit from information collected throughout an entire recording. However, bidirectional processing requires access to future observations and therefore introduces limitations for streaming and real-time applications. The appropriate recurrent direction must reflect the operational requirements of the system.

The output strategy of a CNN-RNN hybrid model depends on the target task. In sequence-level classification, the network may use the final hidden state or an aggregation of hidden states to generate a single prediction for the entire sequence. In frame-level classification, the network produces a prediction at each time step. Sequence-to-sequence applications may use recurrent outputs to generate structured temporal predictions aligned with the original input sequence.

For example, in human activity recognition, a CNN can extract visual features from each frame, while an LSTM learns the temporal evolution of body appearance and movement. The final recurrent representation can be connected to a fully connected classification layer and a softmax function. The model then estimates the probability of each activity category based on the complete visual sequence rather than relying on an isolated image.

Temporal pooling is another method for aggregating CNN features across video frames. Average pooling combines feature representations across time, while maximum pooling retains the strongest activation observed at each feature dimension. These approaches are computationally efficient but may discard the order in which events occur. RNN-based temporal modeling is more suitable when the sequence order itself carries important information.

CNN-RNN hybrid models can also be extended through attention mechanisms. Instead of assigning equal importance to every time step, temporal attention estimates which observations contribute most strongly to the target prediction. For example, a video may contain many frames with little meaningful activity and only a few frames containing the critical action. Temporal attention can emphasize those informative intervals while reducing the influence of irrelevant observations.

A temporal attention module typically computes relevance scores from hidden states and converts them into normalized attention weights. These weights are used to generate a weighted combination of temporal representations. The resulting context vector summarizes the most relevant information across the sequence. This approach allows the model to focus on important events without depending exclusively on the final recurrent state.

Spatial and temporal attention can also be combined within CNN-RNN architectures. Spatial attention identifies important image regions within individual frames, while temporal attention determines which frames or time intervals are most relevant. Such mechanisms are useful when an event involves a specific object or region that changes over time. Their integration allows the network to model both where important visual information appears and when it becomes significant.

In practical video classification systems, the length and sampling frequency of input sequences strongly influence model performance. Processing every frame at the original video frame rate may create unnecessary computational requirements because adjacent frames often contain highly redundant information. Sampling frames at suitable intervals can reduce the sequence length while preserving important visual changes. However, excessive temporal downsampling may remove short-duration events or rapid movements.

Sequence construction must also account for variable video lengths. Some models use fixed-length clips created through temporal sampling, padding, or truncation. Other architectures support variable-length sequences through masking and sequence packing mechanisms. When padding is used, the model must distinguish valid observations from artificial padding values so that temporal representations are not distorted by invalid time steps.

The quality of the CNN feature extractor has a substantial influence on the performance of the complete hybrid model. Pretrained architectures such as ResNet, EfficientNet, and ConvNeXt can provide strong spatial representations through transfer learning. These feature extractors can be used with randomly initialized recurrent layers or fine-tuned jointly with the temporal network. Freezing the CNN initially can reduce training cost, while selective unfreezing allows adaptation to the target visual domain.

End-to-end training allows gradients from the final sequence prediction to update both the CNN and recurrent components. This enables spatial feature extraction to adapt to temporal objectives rather than optimizing only individual-frame representations. However, joint optimization may require more GPU memory and longer training time. A staged training strategy can therefore be useful when computational resources or dataset sizes are limited.

Training CNN-RNN models requires careful management of batch dimensions and sequence dimensions. A typical video input contains batch, time, channel, height, and width dimensions. The CNN generally processes individual frames or flattened batch-time dimensions, after which the resulting feature vectors are reshaped into batch, time, and feature dimensions. These representations are then passed to the recurrent network in chronological order.

The loss function depends on the prediction objective. Cross-entropy loss is commonly used for sequence-level or frame-level classification. Binary cross-entropy can be applied to multilabel activity recognition, while regression losses are appropriate for continuous temporal predictions. For more complex sequence tasks, the objective may combine classification, localization, temporal consistency, or other task-specific losses.

Regularization is important because CNN-RNN hybrid models can contain a large number of trainable parameters. Dropout can reduce overfitting within the CNN or recurrent components, while weight decay constrains model complexity. Data augmentation can improve visual robustness through transformations such as cropping, resizing, color adjustment, and horizontal flipping when appropriate. Temporal augmentation may include random frame sampling, clip cropping, and variations in playback speed.

Evaluation should consider both spatial recognition quality and temporal understanding. Sequence-level accuracy measures whether the model correctly identifies the overall event. Frame-level metrics can evaluate predictions at individual time steps. For action recognition, top-1 and top-5 accuracy are common measures, while precision, recall, and F1-score provide additional information for imbalanced datasets. In temporal event detection, localization accuracy and temporal overlap metrics may also be necessary.

One important limitation of CNN-RNN hybrid architectures is their sequential computation. Unlike fully parallel convolutional operations, recurrent networks generally process time steps in order because each hidden state depends on the previous state. This can reduce training and inference parallelism, particularly for long sequences. Furthermore, information may become less effective over very long temporal intervals despite the gating mechanisms used in LSTMs and GRUs.

Another limitation is that CNN-RNN models typically depend on frame-level visual features and may not explicitly represent fine-grained motion. Two frames can contain similar visual appearances even when the movement between them is significantly different. Optical flow, frame differences, motion-aware convolution, or additional motion feature extraction can provide complementary information to improve temporal understanding.

Two-stream architectures offer one approach to combining spatial appearance and motion information. One stream processes RGB frames to extract appearance features, while another processes optical flow or motion representations. The outputs can be combined before classification or temporal modeling. A CNN-RNN architecture can incorporate these streams by providing appearance and motion features as separate or fused inputs to the recurrent component.

In robotics and Physical AI systems, CNN-RNN hybrid models can support continuous visual perception and temporal state estimation. A robot observing a moving object must understand not only its current appearance but also its recent trajectory and movement behavior. CNN features provide object and scene representations, while recurrent states summarize previous observations. This combination can support activity recognition, visual tracking assistance, and prediction of short-term object behavior.

In industrial inspection, CNN-RNN architectures can analyze video sequences captured from production lines. A single frame may not reveal whether an object is moving correctly, whether a mechanical component is completing its expected motion, or whether a defect develops over time. Temporal modeling can identify abnormal sequences, repeated motion patterns, and changes in process behavior that cannot be fully characterized through independent image classification.

Medical imaging also provides important applications for CNN-RNN hybrid models. In ultrasound, endoscopy, and other dynamic imaging modalities, anatomical structures and pathological patterns may change across consecutive observations. CNNs extract spatial information from individual frames, while recurrent networks model temporal continuity. These combined representations can support event recognition, sequence classification, and analysis of dynamic physiological processes.

Deployment requires consideration of the memory and computational requirements of both network components. The CNN often accounts for a large proportion of spatial feature extraction costs, while the recurrent network introduces sequential processing latency. Feature dimensionality reduction, efficient CNN backbones, mixed-precision inference, and optimized recurrent implementations can improve deployment performance. Real-time systems should measure end-to-end latency rather than evaluating each component independently.

Ultimately, CNN-RNN hybrid models provide a structured approach to combining spatial feature extraction with temporal sequence understanding. CNNs identify visual patterns within individual observations, while RNNs model how those patterns evolve across time. LSTM and GRU architectures extend this capability by preserving relevant information across longer sequences, while attention mechanisms improve the selection of important spatial and temporal information. These combinations provide a practical foundation for video understanding, action recognition, medical imaging, industrial monitoring, and robotic perception systems that require both spatial and temporal intelligence.

합성곱 신경망(Convolutional Neural Network, CNN)과 순환 신경망(Recurrent Neural Network, RNN)은 서로 다른 유형의 정보를 처리하도록 설계되었다. CNN은 이미지와 같은 구조화된 데이터에서 공간적 특징(Spatial Feature)을 추출하는 데 특화되어 있으며, RNN은 순차적 의존성(Sequential Dependency)과 시간적 관계(Temporal Relationship)를 모델링하도록 설계되었다. 이러한 아키텍처를 결합하면 공간 구조와 시간에 따른 변화를 모두 이해할 수 있는 하이브리드 모델(Hybrid Model)을 구성할 수 있다. 이러한 결합은 비디오 분석, 행동 인식, 의료 영상, 로보틱스 및 순차적인 시각 정보가 포함된 다양한 애플리케이션에 특히 유용하다.

일반적인 CNN은 공간 차원에 걸쳐 합성곱 필터(Convolutional Filter)를 적용하여 이미지를 처리한다. 여러 합성곱 계층(Convolutional Layer)을 거치면서 네트워크는 기본적인 에지와 텍스처부터 객체의 부분과 고수준 의미 특징(High-level Semantic Feature)에 이르기까지 계층적인 표현(Hierarchical Representation)을 학습한다. 그러나 일반적인 CNN은 각 입력을 독립적으로 처리하며 이전 관측 정보를 명시적으로 유지하지 않는다. 따라서 추가적인 아키텍처 구성 요소가 없으면 연속적인 비디오 프레임 사이의 시간적 관계를 자연스럽게 표현할 수 없다.

RNN은 이전 시점의 정보를 전달하는 은닉 상태(Hidden State)를 유지함으로써 이러한 한계를 해결한다. 각 시간 단계(Time Step)에서 네트워크는 새로운 입력을 받아 이전 은닉 상태와 결합하고 갱신된 표현을 생성한다. 이러한 순환 메커니즘(Recurrent Mechanism)을 통해 네트워크는 시간적 패턴, 순차적 의존성, 관측 정보의 변화를 학습할 수 있다. CNN의 특징 추출 기능과 결합하면 RNN은 각각의 이미지를 독립적으로 처리하는 대신 시각적 표현의 시퀀스를 처리할 수 있다.

CNN-RNN 하이브리드 모델의 기본 구조는 시각적 특징 추출 단계와 시간적 시퀀스 모델링 단계로 구성된다. 먼저 CNN은 각 이미지 또는 비디오 프레임을 간결한 특징 표현(Feature Representation)으로 변환한다. 이후 이러한 특징 벡터(Feature Vector)를 시간 순서에 따라 배열하여 RNN에 입력한다. 순환 네트워크는 시각 정보가 시간에 따라 어떻게 변화하는지 학습하고 분류, 예측 또는 기타 시퀀스 기반 작업에 적합한 표현을 생성한다.

비디오 이해(Video Understanding)에서 비디오는 일정하거나 가변적인 간격으로 샘플링된 개별 프레임의 시퀀스로 표현할 수 있다. 각 프레임은 객체, 배경, 장면 구조에 대한 공간 정보를 포함한다. 그러나 많은 중요한 사건은 움직임과 시간적 문맥에 따라 의미가 달라지기 때문에 단일 프레임만으로 인식하기 어렵다. 사람이 팔을 들어 올리거나, 문을 열거나, 방을 가로질러 걷는 행동은 여러 프레임에 걸친 변화를 분석할 때 더욱 정확하게 이해할 수 있다.

CNN은 공유 합성곱 가중치(Shared Convolutional Weight)를 사용하여 각 비디오 프레임에서 독립적으로 공간적 특징을 추출한다. 이러한 파라미터 공유(Parameter Sharing)는 시퀀스 전체에 동일한 시각적 특징 추출 과정이 적용되도록 한다. 그 결과 생성된 특징 벡터는 객체와 장면의 외형에 관한 중요한 정보를 보존하면서 원본 이미지의 차원을 줄인다. 이를 통해 순환 네트워크가 긴 시각적 시퀀스를 보다 효율적으로 처리할 수 있다.

특징 추출 이후 CNN의 표현 시퀀스는 RNN의 입력이 된다. 네트워크는 특징 벡터를 시간 순서대로 처리하고 각 시간 단계에서 은닉 상태를 갱신한다. 이전 관측 정보는 순환 연결(Recurrent Connection)을 통해 이후의 표현에 영향을 미칠 수 있다. 그 결과 모델은 이동 방향, 행동 진행 과정, 객체 상태의 변화, 연속적인 시각적 사건 사이의 관계와 같은 시간적 패턴을 학습할 수 있다.

기본 RNN은 CNN-RNN 아키텍처의 시간적 처리 구성 요소로 사용할 수 있다. 그러나 일반적인 RNN은 긴 시퀀스를 학습할 때 기울기 소실(Vanishing Gradient)과 기울기 폭발(Exploding Gradient) 문제를 경험할 수 있다. 시간에 따른 역전파(Backpropagation Through Time) 과정에서 기울기가 여러 순환 단계를 거쳐 전달되면서 지나치게 작아지거나 매우 커질 수 있다. 이러한 문제는 긴 시간 간격에 걸쳐 유용한 정보를 보존하는 것을 어렵게 만든다.

장단기 메모리(Long Short-Term Memory, LSTM) 네트워크는 메모리 셀(Memory Cell)과 게이팅 메커니즘(Gating Mechanism)을 도입하여 이러한 한계를 해결한다. 입력 게이트(Input Gate)는 어떤 새로운 정보를 메모리 셀에 저장할지 제어하고, 망각 게이트(Forget Gate)는 기존 정보 중 어떤 내용을 유지하거나 제거할지 결정한다. 출력 게이트(Output Gate)는 어떤 정보가 은닉 표현에 포함될지 제어한다. 이러한 메커니즘을 통해 LSTM은 관련성이 높은 시간적 정보를 더 긴 시퀀스에 걸쳐 유지할 수 있다.

CNN-LSTM 아키텍처에서는 CNN이 개별 프레임에서 공간적 특징 벡터를 추출하고, LSTM이 해당 특징의 시간적 의존성을 모델링한다. 메모리 셀은 이전 시각적 관측 정보를 유지할 수 있으므로, 여러 변화의 순서에 따라 의미가 결정되는 사건을 인식할 수 있다. 이러한 결합 방식은 비디오 분류, 인간 행동 인식, 의료 비디오 분석, 시각적 사건 예측 등에 폭넓게 활용되어 왔다.

게이트 순환 유닛(Gated Recurrent Unit, GRU) 네트워크는 시간적 정보를 모델링하는 또 다른 효과적인 메커니즘을 제공한다. GRU는 갱신 게이트(Update Gate)와 리셋 게이트(Reset Gate)를 사용하여 은닉 상태를 통해 전달되는 정보를 조절한다. LSTM과 달리 별도의 메모리 셀을 유지하지 않으며 일반적으로 더 적은 게이팅 연산을 사용한다. 이러한 간결한 구조는 시간적 의존성을 모델링하는 능력을 유지하면서 파라미터 요구량과 연산 오버헤드를 줄일 수 있다.

CNN-GRU 하이브리드 모델은 연산 효율성이 중요하거나 사용 가능한 학습 데이터셋이 상대적으로 제한적인 경우에 유용하다. 이러한 모델은 연속적인 관측 정보 사이의 시간적 문맥을 유지하면서 시각적 특징 시퀀스를 처리할 수 있다. LSTM과 GRU 중 어떤 아키텍처를 선택할지는 시퀀스의 복잡성, 데이터셋 특성, 모델 용량, 학습 안정성, 추론 요구사항에 따라 달라진다. 어느 한 아키텍처가 모든 시각적 시퀀스 작업에서 항상 우수한 것은 아니다.

RNN이 정보를 처리하는 방향 역시 최종적인 시간적 표현에 영향을 미친다. 단방향 RNN(Unidirectional RNN)은 시퀀스의 시작부터 끝까지 관측 정보를 처리한다. 이는 미래 프레임을 사용할 수 없는 실시간 애플리케이션에 적합하다. 양방향 RNN(Bidirectional RNN)은 순방향과 역방향 모두에서 시퀀스를 처리하므로 각 시간 단계가 이전 관측 정보와 이후 관측 정보를 모두 반영할 수 있다.

양방향 LSTM(Bidirectional LSTM)과 GRU 아키텍처는 예측 전에 전체 입력 시퀀스를 확보할 수 있는 경우 시퀀스 이해 능력을 향상할 수 있다. 예를 들어 오프라인 비디오 분류(Offline Video Classification)는 전체 녹화 과정에서 수집된 정보를 활용할 수 있다. 그러나 양방향 처리는 미래 관측 정보에 접근해야 하므로 스트리밍(Streaming) 및 실시간 애플리케이션에 제약을 발생시킨다. 따라서 적절한 순환 방향은 실제 시스템의 운영 요구사항을 반영하여 결정해야 한다.

CNN-RNN 하이브리드 모델의 출력 전략은 대상 작업에 따라 달라진다. 시퀀스 수준 분류(Sequence-level Classification)에서는 마지막 은닉 상태 또는 여러 은닉 상태를 집계한 표현을 사용하여 전체 시퀀스에 대한 단일 예측을 생성할 수 있다. 프레임 수준 분류(Frame-level Classification)에서는 각 시간 단계마다 예측을 생성한다. 시퀀스 대 시퀀스(Sequence-to-Sequence) 애플리케이션에서는 순환 출력을 사용하여 원본 입력 시퀀스와 시간적으로 정렬된 구조화된 예측을 생성할 수 있다.

예를 들어 인간 행동 인식(Human Activity Recognition)에서는 CNN이 각 프레임에서 시각적 특징을 추출하고, LSTM이 신체 외형과 움직임의 시간적 변화를 학습할 수 있다. 최종 순환 표현은 완전 연결 분류 계층(Fully Connected Classification Layer)과 소프트맥스 함수(Softmax Function)에 연결할 수 있다. 이 모델은 독립적인 이미지 하나에 의존하지 않고 전체 시각적 시퀀스를 기반으로 각 행동 범주의 확률을 추정한다.

시간적 풀링(Temporal Pooling)은 비디오 프레임 전체에 걸쳐 CNN 특징을 집계하는 또 다른 방법이다. 평균 풀링(Average Pooling)은 시간에 따른 특징 표현을 결합하고, 최대 풀링(Maximum Pooling)은 각 특징 차원에서 관측된 가장 강한 활성화를 유지한다. 이러한 접근 방식은 연산 효율성이 높지만 사건이 발생한 순서를 제거할 수 있다. 따라서 시퀀스의 순서 자체가 중요한 정보를 포함하는 경우에는 RNN 기반 시간 모델링이 더 적합하다.

CNN-RNN 하이브리드 모델은 주의 메커니즘(Attention Mechanism)을 통해서도 확장할 수 있다. 모든 시간 단계에 동일한 중요도를 부여하는 대신, 시간적 주의(Temporal Attention)는 특정 예측에 가장 크게 기여하는 관측 정보를 추정한다. 예를 들어 비디오에는 의미 있는 활동이 거의 없는 프레임이 다수 포함되어 있고, 중요한 행동이 나타나는 프레임은 일부에 불과할 수 있다. 시간적 주의는 관련성이 높은 구간을 강조하고 중요하지 않은 관측 정보의 영향을 줄일 수 있다.

시간적 주의 모듈(Temporal Attention Module)은 일반적으로 은닉 상태로부터 관련성 점수(Relevance Score)를 계산하고 이를 정규화된 주의 가중치(Normalized Attention Weight)로 변환한다. 이 가중치는 시간적 표현의 가중 합을 생성하는 데 사용된다. 이렇게 생성된 문맥 벡터(Context Vector)는 시퀀스 전체에서 가장 관련성이 높은 정보를 요약한다. 이를 통해 모델은 마지막 순환 상태에만 의존하지 않고 중요한 사건에 집중할 수 있다.

공간 주의(Spatial Attention)와 시간적 주의(Temporal Attention)는 CNN-RNN 아키텍처 내부에서 결합할 수도 있다. 공간 주의는 개별 프레임 내부에서 중요한 이미지 영역을 식별하고, 시간적 주의는 어떤 프레임이나 시간 구간이 가장 관련성이 높은지 결정한다. 이러한 메커니즘은 특정 객체나 영역이 시간에 따라 변화하는 사건에서 유용하다. 두 가지를 통합하면 네트워크는 중요한 시각 정보가 어디에 나타나는지와 언제 중요해지는지를 모두 모델링할 수 있다.

실제 비디오 분류 시스템에서는 입력 시퀀스의 길이와 샘플링 빈도가 모델 성능에 큰 영향을 미친다. 원본 비디오의 모든 프레임을 원래 프레임률로 처리하면 불필요한 연산 요구량이 발생할 수 있다. 인접한 프레임에는 중복된 정보가 포함되는 경우가 많기 때문이다. 적절한 간격으로 프레임을 샘플링하면 중요한 시각적 변화를 보존하면서 시퀀스 길이를 줄일 수 있다. 그러나 시간적 다운샘플링(Temporal Downsampling)이 지나치게 많으면 짧은 시간 동안 발생하는 사건이나 빠른 움직임이 제거될 수 있다.

시퀀스를 구성할 때는 비디오 길이의 가변성도 고려해야 한다. 일부 모델은 시간적 샘플링(Temporal Sampling), 패딩(Padding), 절단(Truncation)을 통해 고정 길이 클립(Fixed-length Clip)을 생성한다. 다른 아키텍처는 마스킹(Masking)과 시퀀스 패킹(Sequence Packing) 메커니즘을 사용하여 가변 길이 시퀀스를 지원한다. 패딩을 사용하는 경우 모델은 유효한 관측 정보와 인위적으로 추가된 패딩 값을 구분해야 한다. 그렇지 않으면 시간적 표현이 유효하지 않은 시간 단계의 영향을 받을 수 있다.

CNN 특징 추출기의 품질은 전체 하이브리드 모델의 성능에 상당한 영향을 미친다. ResNet, EfficientNet, ConvNeXt와 같은 사전 학습 아키텍처(Pretrained Architecture)는 전이 학습(Transfer Learning)을 통해 강력한 공간 표현을 제공할 수 있다. 이러한 특징 추출기는 무작위로 초기화된 순환 계층과 함께 사용하거나 시간 네트워크와 공동으로 미세 조정할 수 있다. 초기 단계에서 CNN을 동결(Freeze)하면 학습 비용을 줄일 수 있으며, 선택적으로 동결을 해제(Unfreeze)하면 대상 시각 도메인에 적응할 수 있다.

종단 간 학습(End-to-End Training)은 최종 시퀀스 예측에서 발생한 기울기가 CNN과 순환 구성 요소 모두를 갱신하도록 한다. 이를 통해 공간적 특징 추출은 개별 프레임 표현만 최적화하는 것이 아니라 시간적 목적에 맞게 조정될 수 있다. 그러나 공동 최적화(Joint Optimization)는 더 많은 GPU 메모리와 긴 학습 시간을 요구할 수 있다. 따라서 연산 자원이나 데이터셋 크기가 제한된 경우에는 단계적 학습 전략(Staged Training Strategy)이 유용할 수 있다.

CNN-RNN 모델의 학습에서는 배치 차원(Batch Dimension)과 시퀀스 차원(Sequence Dimension)을 신중하게 관리해야 한다. 일반적인 비디오 입력은 배치, 시간, 채널, 높이, 너비 차원을 포함한다. CNN은 일반적으로 개별 프레임이나 배치와 시간 차원을 결합한 형태를 처리한다. 이후 생성된 특징 벡터는 배치, 시간, 특징 차원으로 다시 구성된다. 이렇게 생성된 표현은 시간 순서에 따라 순환 네트워크에 전달된다.

손실 함수(Loss Function)는 예측 목적에 따라 달라진다. 교차 엔트로피 손실(Cross-Entropy Loss)은 시퀀스 수준 또는 프레임 수준 분류에 일반적으로 사용된다. 이진 교차 엔트로피(Binary Cross-Entropy)는 다중 레이블 행동 인식(Multilabel Activity Recognition)에 적용할 수 있으며, 회귀 손실(Regression Loss)은 연속적인 시간적 예측에 적합하다. 더 복잡한 시퀀스 작업에서는 분류, 위치 추정, 시간적 일관성 또는 기타 작업별 손실을 결합할 수 있다.

CNN-RNN 하이브리드 모델은 많은 학습 가능 파라미터를 포함할 수 있으므로 정규화(Regularization)가 중요하다. 드롭아웃(Dropout)은 CNN 또는 순환 구성 요소 내부의 과적합(Overfitting)을 줄일 수 있으며, 가중치 감쇠(Weight Decay)는 모델 복잡성을 제한한다. 데이터 증강(Data Augmentation)은 적절한 경우 자르기, 크기 조정, 색상 조정, 수평 뒤집기와 같은 변환을 통해 시각적 강건성을 개선할 수 있다. 시간적 증강(Temporal Augmentation)에는 무작위 프레임 샘플링, 클립 자르기, 재생 속도 변화 등이 포함될 수 있다.

평가에서는 공간적 인식 품질과 시간적 이해 능력을 모두 고려해야 한다. 시퀀스 수준 정확도(Sequence-level Accuracy)는 모델이 전체 사건을 올바르게 식별하는지 측정한다. 프레임 수준 지표(Frame-level Metric)는 개별 시간 단계의 예측을 평가할 수 있다. 행동 인식에서는 Top-1 및 Top-5 정확도가 일반적인 평가 지표이며, 정밀도, 재현율, F1 점수(F1-score)는 불균형 데이터셋에 대한 추가적인 정보를 제공한다. 시간적 사건 탐지(Temporal Event Detection)에서는 위치 추정 정확도와 시간적 중첩 지표도 필요할 수 있다.

CNN-RNN 하이브리드 아키텍처의 중요한 한계 중 하나는 순차적 연산(Sequential Computation)이다. 완전히 병렬화할 수 있는 합성곱 연산과 달리, 순환 네트워크는 일반적으로 각 은닉 상태가 이전 상태에 의존하기 때문에 시간 단계를 순서대로 처리한다. 이로 인해 특히 긴 시퀀스에서 학습과 추론의 병렬 처리 능력이 감소할 수 있다. 또한 LSTM과 GRU의 게이팅 메커니즘을 사용하더라도 매우 긴 시간 간격에서는 정보의 유효성이 감소할 수 있다.

또 다른 한계는 CNN-RNN 모델이 일반적으로 프레임 수준의 시각적 특징에 의존하며 세밀한 움직임을 명시적으로 표현하지 못할 수 있다는 점이다. 두 프레임은 시각적 외형이 유사하더라도 그 사이에 발생한 움직임은 상당히 다를 수 있다. 광학 흐름(Optical Flow), 프레임 차이(Frame Difference), 움직임 인식 합성곱(Motion-aware Convolution), 추가적인 움직임 특징 추출을 통해 시간적 이해 능력을 개선할 수 있다.

투 스트림 아키텍처(Two-stream Architecture)는 공간적 외형과 움직임 정보를 결합하는 하나의 접근 방식이다. 하나의 스트림은 RGB 프레임을 처리하여 외형 특징(Appearance Feature)을 추출하고, 다른 스트림은 광학 흐름이나 움직임 표현(Motion Representation)을 처리한다. 두 스트림의 출력은 분류 또는 시간적 모델링 이전에 결합할 수 있다. CNN-RNN 아키텍처는 외형 및 움직임 특징을 순환 구성 요소에 별도의 입력이나 융합된 입력으로 제공함으로써 이러한 스트림을 통합할 수 있다.

로보틱스와 피지컬 AI(Physical AI) 시스템에서 CNN-RNN 하이브리드 모델은 연속적인 시각 인식과 시간적 상태 추정(Temporal State Estimation)을 지원할 수 있다. 움직이는 객체를 관찰하는 로봇은 현재 외형뿐만 아니라 최근의 이동 궤적과 움직임 특성도 이해해야 한다. CNN 특징은 객체와 장면의 표현을 제공하고, 순환 상태는 이전 관측 정보를 요약한다. 이러한 결합은 행동 인식, 시각적 추적 지원(Visual Tracking Assistance), 단기 객체 행동 예측을 지원할 수 있다.

산업 검사(Industrial Inspection)에서는 CNN-RNN 아키텍처를 생산 라인에서 촬영한 비디오 시퀀스 분석에 활용할 수 있다. 단일 프레임만으로는 객체가 올바르게 이동하는지, 기계 부품이 예상된 움직임을 완료하고 있는지, 결함이 시간에 따라 발생하는지를 확인하기 어려울 수 있다. 시간적 모델링은 독립적인 이미지 분류만으로는 완전히 파악할 수 없는 비정상적인 시퀀스, 반복적인 움직임 패턴, 공정 동작의 변화를 식별할 수 있다.

의료 영상(Medical Imaging) 역시 CNN-RNN 하이브리드 모델의 중요한 적용 분야이다. 초음파, 내시경 및 기타 동적 영상 방식에서는 연속적인 관측에 따라 해부학적 구조와 병리학적 패턴이 변화할 수 있다. CNN은 개별 프레임에서 공간 정보를 추출하고, 순환 네트워크는 시간적 연속성을 모델링한다. 이렇게 결합된 표현은 사건 인식, 시퀀스 분류, 동적 생리학적 과정의 분석을 지원할 수 있다.

배포 과정에서는 두 네트워크 구성 요소의 메모리 및 연산 요구사항을 고려해야 한다. CNN은 일반적으로 공간적 특징 추출 비용의 상당 부분을 차지하며, 순환 네트워크는 순차적 처리에 따른 지연 시간을 발생시킨다. 특징 차원 축소(Feature Dimensionality Reduction), 효율적인 CNN 백본, 혼합 정밀도 추론(Mixed-Precision Inference), 최적화된 순환 연산 구현은 배포 성능을 개선할 수 있다. 실시간 시스템에서는 각 구성 요소를 개별적으로 평가하는 대신 종단 간 지연 시간(End-to-End Latency)을 측정해야 한다.

궁극적으로 CNN-RNN 하이브리드 모델은 공간적 특징 추출과 시간적 시퀀스 이해를 결합하기 위한 체계적인 접근 방식을 제공한다. CNN은 개별 관측 정보 내부의 시각적 패턴을 식별하고, RNN은 이러한 패턴이 시간에 따라 어떻게 변화하는지 모델링한다. LSTM과 GRU 아키텍처는 긴 시퀀스에 걸쳐 관련 정보를 보존함으로써 이러한 능력을 확장하며, 주의 메커니즘은 중요한 공간 및 시간 정보를 선택하는 능력을 개선한다. 이러한 결합은 공간적 지능과 시간적 지능을 모두 요구하는 비디오 이해, 행동 인식, 의료 영상, 산업 모니터링, 로봇 인식 시스템을 구현하기 위한 실용적인 기반을 제공한다.

## 15.03 3D CNNs for Video and Volumes [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Three-Dimensional Convolutional Neural Networks (3D CNNs) extend conventional convolutional neural networks by introducing an additional dimension into the feature extraction process. While traditional two-dimensional CNNs process spatial information across image height and width, 3D CNNs operate across spatial and depth dimensions. This additional dimension enables networks to capture relationships between consecutive video frames or neighboring slices in volumetric data. Consequently, 3D CNNs are particularly useful for video understanding, action recognition, medical imaging, scientific visualization, and other applications involving spatial-temporal or volumetric information.

A conventional 2D convolution applies a two-dimensional kernel across the height and width of an input image. Each operation extracts local spatial patterns such as edges, textures, corners, and object structures. When processing video, a 2D CNN typically analyzes individual frames independently or extracts frame-level features before applying a separate temporal modeling mechanism. Although this approach can capture spatial appearance effectively, it does not directly learn motion patterns within the convolution operation itself.

A 3D convolution introduces a temporal or volumetric dimension into the kernel. Instead of operating only across image height and width, the kernel moves across height, width, and depth. For video applications, the depth dimension usually represents time, while for medical and scientific applications, it can represent physical depth or sequential volume slices. This structure enables the network to learn spatial and temporal or volumetric relationships simultaneously.

The input to a 3D CNN is commonly represented as a five-dimensional tensor containing batch size, channels, depth, height, and width. In video processing, the depth dimension corresponds to the number of sampled frames in a clip. In volumetric imaging, it represents the number of slices along a physical axis. Each convolutional layer transforms this tensor into a new feature representation while preserving or modifying its spatial and depth dimensions according to the kernel size, stride, and padding.

A 3D convolutional kernel contains weights distributed across three dimensions. For example, a kernel with dimensions three by three by three examines a local region spanning three depth positions, three vertical positions, and three horizontal positions. The operation aggregates information from this three-dimensional neighborhood to generate an output feature value. By learning these filters, the network can identify patterns that extend across both spatial positions and adjacent temporal or volumetric locations.

One important advantage of 3D convolution is its ability to learn motion-related patterns directly from video data. A moving object changes its position and appearance across consecutive frames. A 3D kernel can observe these changes within its receptive field and learn local motion structures such as directional movement, expansion, contraction, and temporal transitions. Unlike independent frame processing, this approach integrates spatial appearance and short-term temporal information within the same feature extraction operation.

The temporal receptive field of a 3D CNN determines how many consecutive frames can influence a particular feature representation. Increasing the temporal kernel size or stacking additional convolutional layers expands the temporal context. This allows the network to recognize increasingly complex movement patterns and action sequences. However, a larger temporal receptive field also increases computational requirements and may make optimization more difficult.

Three-dimensional convolution is not limited to video. Volumetric data generated by computed tomography, magnetic resonance imaging, microscopy, and industrial scanning systems also contains meaningful relationships across depth. In these applications, neighboring slices often represent continuous anatomical structures or physical objects. A 3D CNN can process these slices jointly and learn spatial relationships that would be difficult to capture by analyzing each two-dimensional slice independently.

In medical imaging, two-dimensional CNNs may identify features within individual slices but can lose important information about anatomical continuity across adjacent slices. A tumor, blood vessel, or organ structure may extend across multiple slices, and its three-dimensional shape can be important for diagnosis or segmentation. Three-dimensional CNNs preserve this spatial continuity and allow the model to learn volumetric patterns associated with anatomical structures and pathological regions.

The distinction between 2D and 3D convolution also affects model architecture and resource requirements. A 3D kernel introduces additional parameters compared with a 2D kernel of equivalent channel dimensions. For example, a three-by-three-by-three kernel contains 27 spatial-depth positions, whereas a three-by-three 2D kernel contains nine. This increases computational operations and memory requirements, particularly when feature maps contain many channels or large volumetric dimensions.

The computational cost of 3D CNNs can become substantial when processing high-resolution videos or large medical volumes. A video clip containing many frames requires the network to maintain feature representations across an additional dimension. Similarly, high-resolution volumetric scans can contain hundreds of slices. The resulting activation tensors may consume significant GPU memory during training, making batch size selection and memory optimization important engineering considerations.

Several architectural strategies can reduce the computational burden of 3D convolution. Smaller kernels, reduced channel widths, spatial downsampling, and carefully selected temporal strides can decrease processing requirements. Some architectures also use factorized convolutions to separate spatial and temporal feature extraction. These approaches seek to retain the advantages of three-dimensional representation while reducing the computational cost associated with fully three-dimensional operations.

Factorized 3D convolution separates a three-dimensional operation into multiple simpler operations. One common strategy applies spatial convolution first and temporal convolution afterward. The spatial operation extracts appearance features within individual frames, while the temporal operation models changes across frames. This decomposition can reduce computational requirements and provide a more explicit separation between spatial and temporal information.

Another approach uses separate spatial and temporal convolutional kernels within a single network block. Spatial convolution processes height and width, while temporal convolution processes the depth or time dimension. Such architectures can provide greater flexibility in balancing spatial feature extraction and temporal modeling. Their effectiveness depends on the task, the dimensional characteristics of the input data, and the available computing resources.

The R(2+1)D architecture is an influential example of factorized three-dimensional convolution. It replaces a full 3D convolution with a spatial 2D convolution followed by a temporal 1D convolution. An intermediate nonlinear activation is introduced between these operations. This structure can improve optimization by increasing the number of nonlinear transformations while reducing or redistributing the computational cost compared with a conventional 3D convolution.

Another important architecture is the Inflated 3D ConvNet, commonly known as I3D. It extends successful 2D image classification architectures into the temporal dimension by inflating two-dimensional convolution and pooling filters into three dimensions. Pretrained 2D weights can be expanded to initialize the corresponding 3D filters. This approach allows models to benefit from image-based pretraining while learning spatiotemporal representations from video datasets.

I3D demonstrated the value of combining spatial image representations with temporal information for video recognition. Instead of relying exclusively on independently processed frames, the network learns features from short video segments. This allows it to recognize actions whose meanings depend on movement, object interactions, and temporal changes. The architecture also established an important foundation for subsequent research into efficient and scalable 3D video models.

The C3D architecture is another representative 3D CNN designed for video feature learning. It uses small three-dimensional convolutional kernels throughout the network to capture local spatiotemporal information. By consistently applying three-dimensional operations, C3D learns hierarchical representations of motion and appearance. These representations can be used for video classification, action recognition, and feature extraction for downstream video understanding tasks.

SlowFast networks introduce a dual-pathway architecture for video recognition. The slow pathway processes video frames at a relatively low sampling rate to capture semantic information and spatial appearance. The fast pathway processes frames at a higher sampling rate with fewer channels to capture rapidly changing motion information. Information is exchanged between the two pathways through lateral connections, allowing the network to combine detailed temporal information with strong semantic representations.

The design of SlowFast reflects an important observation about video understanding. Semantic information often changes relatively slowly, while motion information can change rapidly between consecutive frames. Processing all information at the same temporal resolution may be inefficient. A dual-pathway architecture addresses this issue by assigning different temporal sampling rates and computational capacities to appearance and motion processing.

Three-dimensional CNNs can also be combined with recurrent neural networks and attention mechanisms. A 3D CNN may first extract short-term spatiotemporal features from video clips, while an LSTM or GRU models longer temporal dependencies between clips. Attention mechanisms can then identify the most relevant frames, temporal segments, or spatial regions. These hybrid designs are useful when an application requires both local motion recognition and long-term event understanding.

In video action recognition, 3D CNNs are particularly valuable because many human actions are defined by movement rather than static appearance. Activities such as running, jumping, throwing, sitting, and opening objects require an understanding of how visual structures change over time. A 3D CNN learns motion-sensitive representations directly from consecutive frames and can distinguish actions that appear similar in individual images.

Video classification systems commonly divide long recordings into shorter clips. Each clip contains a fixed number of sampled frames and is processed by a 3D CNN. The resulting feature representation can be used to predict an action category. For longer recordings, predictions from multiple clips can be aggregated using average pooling, maximum pooling, or learned temporal aggregation mechanisms.

Three-dimensional CNNs also support video event detection and temporal localization. Instead of assigning one label to an entire recording, a system may need to identify when a particular action begins and ends. Spatiotemporal feature maps provide information about both spatial appearance and temporal progression. Detection heads can use these representations to estimate event categories and temporal boundaries.

In semantic segmentation of volumetric data, 3D CNNs can generate dense predictions throughout a three-dimensional volume. Each voxel receives a predicted class or probability distribution rather than each image pixel being processed independently. This is especially important in medical applications where anatomical structures and pathological regions extend across multiple slices. Three-dimensional segmentation can preserve structural continuity and improve volumetric shape representation.

The 3D U-Net architecture is a well-known example of volumetric segmentation. It extends the encoder-decoder structure of conventional U-Net into three dimensions. The encoder progressively extracts hierarchical volumetric features while reducing spatial resolution. The decoder reconstructs higher-resolution representations using upsampling and skip connections. These skip connections transfer fine-grained information from earlier layers to corresponding decoder stages, helping preserve spatial details.

In medical image analysis, 3D U-Net and related architectures are used for organ segmentation, tumor delineation, lesion detection, and anatomical structure analysis. Their ability to process entire volumes or volumetric patches allows them to learn relationships across adjacent slices. However, training on complete high-resolution medical volumes may require substantial memory, so patch-based training and overlapping inference are commonly used.

Patch-based processing divides a large volumetric image into smaller three-dimensional regions. The model is trained on these patches rather than entire volumes, reducing memory requirements and allowing larger training batches. During inference, predictions from overlapping patches can be combined to reconstruct the complete volume. Careful patch selection is important to ensure that relevant structures are sufficiently represented and that predictions near patch boundaries remain consistent.

Training 3D CNNs requires particular attention to data preparation and normalization. Video datasets may contain different frame rates, resolutions, and recording durations. Standardizing frame sampling and spatial dimensions helps establish consistent model inputs. Volumetric datasets may contain different voxel spacings, slice thicknesses, and physical coordinate systems. Resampling and spatial normalization are therefore important for ensuring that the model learns meaningful three-dimensional relationships.

Data augmentation for 3D CNNs must preserve the relationships between neighboring frames or volume slices. Spatial transformations such as rotation, translation, cropping, and scaling should generally be applied consistently across the entire clip or volume. Applying unrelated transformations to individual frames can create artificial motion patterns, while inconsistent transformations across medical slices can distort anatomical continuity.

Temporal augmentation is especially relevant for video applications. Random temporal cropping, frame-rate variation, and playback speed changes can improve robustness to differences in movement duration and recording conditions. However, augmentation must preserve the semantic meaning of the target action. For example, reversing a video sequence may change the meaning of an action, making temporal reversal inappropriate for certain recognition tasks.

The choice of loss function depends on the application. Cross-entropy loss is commonly used for video classification and volumetric segmentation. Dice loss is particularly useful in medical segmentation when foreground regions occupy a small proportion of the volume. Combined objectives can integrate cross-entropy and Dice loss to improve both voxel-level classification and region-level overlap. Regression losses may be used when the model predicts continuous physical or temporal quantities.

Evaluation metrics must also reflect the characteristics of three-dimensional data. Video classification commonly uses top-1 accuracy, top-5 accuracy, precision, recall, and F1-score. Action localization may require temporal Intersection over Union and mean Average Precision. Volumetric segmentation frequently uses Dice similarity coefficient, volumetric IoU, sensitivity, specificity, and surface distance metrics. These measures provide complementary information about classification quality and spatial accuracy.

A significant challenge in 3D CNN evaluation is the difference between computational performance and practical system performance. A model may achieve high accuracy but require excessive GPU memory or inference time. Video applications must consider frames processed per second, clip duration, temporal latency, and throughput. Medical applications must consider volume processing time, memory consumption, and segmentation quality across different scanners and imaging protocols.

In robotics and Physical AI systems, 3D CNNs can support perception from video streams and volumetric sensors. A robot may need to understand the motion of people, objects, or mechanical components while maintaining awareness of spatial structure. Three-dimensional convolution can capture short-term movement patterns directly from visual sequences, while volumetric inputs from depth sensors can provide information about three-dimensional geometry and object structure.

Industrial applications include defect analysis using volumetric scanning, motion monitoring of mechanical components, and automated inspection of objects moving through production systems. A conventional 2D image may reveal surface appearance but fail to capture internal structural defects or motion-dependent abnormalities. Three-dimensional feature extraction can combine information across depth or time to provide more comprehensive representations for inspection and monitoring.

Despite these advantages, 3D CNNs have limitations. Their computational and memory requirements are generally higher than those of comparable 2D CNNs. They may also require larger training datasets because the model must learn more complex relationships across spatial and temporal dimensions. When only limited training data is available, transfer learning, pretrained backbones, strong regularization, and carefully designed augmentation strategies become especially important.

Deployment introduces additional engineering challenges. Not all edge accelerators support three-dimensional convolution with the same efficiency as conventional two-dimensional operations. Model conversion, operator compatibility, tensor memory layout, and inference engine support must be validated. Quantization and mixed-precision inference can reduce resource requirements, but numerical accuracy and task performance should be evaluated after optimization.

The selection between 2D CNNs, 3D CNNs, and hybrid architectures should depend on the information required by the target application. If individual-frame appearance is sufficient, a 2D CNN may provide a more efficient solution. If local temporal relationships or volumetric structures are essential, a 3D CNN may provide a more appropriate representation. When long-term temporal dependencies are also important, combining 3D convolution with recurrent or attention-based components may offer additional benefits.

Ultimately, 3D CNNs extend convolutional feature extraction from two-dimensional spatial analysis to three-dimensional spatial-temporal and volumetric representation learning. Their ability to process neighboring frames or volume slices jointly enables the recognition of motion patterns, anatomical continuity, and complex three-dimensional structures. Through architectures such as C3D, I3D, R(2+1)D, SlowFast, and 3D U-Net, three-dimensional convolution has become an important foundation for video understanding, medical image analysis, industrial inspection, and advanced robotic perception systems.

3차원 합성곱 신경망(Three-Dimensional Convolutional Neural Network, 3D CNN)은 기존 합성곱 신경망의 특징 추출 과정에 추가적인 차원을 도입하여 확장한 모델이다. 기존의 2차원 합성곱 신경망(2D CNN)이 이미지의 높이와 너비에 걸친 공간 정보를 처리하는 반면, 3D CNN은 공간 차원과 깊이 차원을 함께 처리한다. 이러한 추가 차원을 통해 네트워크는 연속적인 비디오 프레임이나 체적 데이터(Volumetric Data)의 인접 슬라이스 사이의 관계를 포착할 수 있다. 따라서 3D CNN은 비디오 이해, 행동 인식, 의료 영상, 과학적 시각화 및 시공간 정보나 체적 정보를 포함하는 다양한 애플리케이션에 특히 유용하다.

기존의 2차원 합성곱(2D Convolution)은 입력 이미지의 높이와 너비를 따라 2차원 커널을 적용한다. 각 연산은 에지, 텍스처, 모서리, 객체 구조와 같은 국소적인 공간 패턴을 추출한다. 비디오를 처리할 때 2D CNN은 일반적으로 개별 프레임을 독립적으로 분석하거나 프레임 수준의 특징을 추출한 후 별도의 시간적 모델링 메커니즘을 적용한다. 이러한 접근 방식은 공간적 외형을 효과적으로 포착할 수 있지만, 합성곱 연산 자체에서 움직임 패턴을 직접 학습하지는 못한다.

3차원 합성곱(3D Convolution)은 커널에 시간적 또는 체적적 차원을 추가한다. 이미지의 높이와 너비에만 연산을 수행하는 대신, 커널은 높이, 너비, 깊이를 따라 이동한다. 비디오 애플리케이션에서 깊이 차원은 일반적으로 시간을 나타내며, 의료 및 과학 애플리케이션에서는 물리적 깊이나 연속적인 체적 슬라이스를 나타낼 수 있다. 이러한 구조를 통해 네트워크는 공간적 관계와 시간적 또는 체적적 관계를 동시에 학습할 수 있다.

3D CNN의 입력은 일반적으로 배치 크기(Batch Size), 채널(Channel), 깊이(Depth), 높이(Height), 너비(Width)를 포함하는 5차원 텐서(Five-dimensional Tensor)로 표현된다. 비디오 처리에서는 깊이 차원이 하나의 클립에서 샘플링된 프레임의 개수에 해당한다. 체적 영상에서는 물리적 축을 따라 배열된 슬라이스의 개수를 나타낸다. 각 합성곱 계층은 커널 크기, 스트라이드, 패딩 설정에 따라 공간 및 깊이 차원을 유지하거나 변경하면서 입력 텐서를 새로운 특징 표현으로 변환한다.

3차원 합성곱 커널(3D Convolutional Kernel)은 세 가지 차원에 걸쳐 분포된 가중치를 포함한다. 예를 들어, 3×3×3 크기의 커널은 깊이 방향으로 3개 위치, 수직 방향으로 3개 위치, 수평 방향으로 3개 위치를 포함하는 국소 영역을 관찰한다. 이 연산은 3차원 이웃 영역의 정보를 집계하여 출력 특징 값을 생성한다. 네트워크는 이러한 필터를 학습함으로써 공간적 위치와 인접한 시간적 또는 체적적 위치에 걸쳐 확장되는 패턴을 식별할 수 있다.

3D 합성곱의 중요한 장점 중 하나는 비디오 데이터로부터 움직임과 관련된 패턴을 직접 학습할 수 있다는 점이다. 움직이는 객체는 연속적인 프레임에 걸쳐 위치와 외형이 변화한다. 3D 커널은 수용 영역(Receptive Field) 내부에서 이러한 변화를 관찰하고 방향성 움직임, 확장, 수축, 시간적 전이와 같은 국소적인 움직임 구조를 학습할 수 있다. 독립적인 프레임 처리를 사용하는 방식과 달리, 이러한 접근 방식은 동일한 특징 추출 연산 안에서 공간적 외형과 단기 시간 정보를 통합한다.

3D CNN의 시간적 수용 영역(Temporal Receptive Field)은 특정 특징 표현에 영향을 미칠 수 있는 연속적인 프레임의 개수를 결정한다. 시간적 커널 크기를 증가시키거나 추가적인 합성곱 계층을 쌓으면 시간적 문맥(Temporal Context)이 확장된다. 이를 통해 네트워크는 점점 더 복잡한 움직임 패턴과 행동 시퀀스를 인식할 수 있다. 그러나 시간적 수용 영역이 커질수록 연산 요구량이 증가하고 최적화가 어려워질 수 있다.

3차원 합성곱은 비디오에만 제한되지 않는다. 컴퓨터 단층촬영(Computed Tomography, CT), 자기공명영상(Magnetic Resonance Imaging, MRI), 현미경 영상, 산업용 스캐닝 시스템에서 생성되는 체적 데이터 역시 깊이 방향으로 의미 있는 관계를 포함한다. 이러한 애플리케이션에서는 인접한 슬라이스가 연속적인 해부학적 구조나 물리적 객체를 나타내는 경우가 많다. 3D CNN은 이러한 슬라이스를 함께 처리하여 각 2차원 슬라이스를 독립적으로 분석하는 방식으로는 포착하기 어려운 공간적 관계를 학습할 수 있다.

의료 영상(Medical Imaging)에서 2차원 CNN은 개별 슬라이스 내부의 특징을 식별할 수 있지만, 인접한 슬라이스에 걸친 해부학적 연속성에 관한 중요한 정보를 잃을 수 있다. 종양, 혈관, 장기 구조는 여러 슬라이스에 걸쳐 확장될 수 있으며, 이러한 구조의 3차원 형태는 진단이나 세그멘테이션에 중요할 수 있다. 3D CNN은 이러한 공간적 연속성을 보존하고 해부학적 구조 및 병리학적 영역과 관련된 체적 패턴을 학습할 수 있도록 한다.

2차원 합성곱과 3차원 합성곱의 차이는 모델 아키텍처와 자원 요구사항에도 영향을 미친다. 3D 커널은 동일한 채널 차원을 가진 2D 커널보다 더 많은 파라미터를 포함한다. 예를 들어, 3×3×3 커널은 27개의 공간 및 깊이 위치를 포함하는 반면, 3×3 크기의 2D 커널은 9개를 포함한다. 이로 인해 연산량과 메모리 요구량이 증가하며, 특히 특징 맵에 많은 채널이 포함되거나 체적 차원이 큰 경우 그 영향이 커진다.

3D CNN의 연산 비용은 고해상도 비디오나 대규모 의료 영상 체적을 처리할 때 상당히 증가할 수 있다. 많은 프레임을 포함하는 비디오 클립은 네트워크가 추가적인 차원에 걸쳐 특징 표현을 유지하도록 요구한다. 마찬가지로 고해상도 체적 스캔에는 수백 개의 슬라이스가 포함될 수 있다. 이로 인해 생성되는 활성화 텐서(Activation Tensor)는 학습 중 상당한 GPU 메모리를 사용할 수 있으므로 배치 크기 선택과 메모리 최적화가 중요한 엔지니어링 고려사항이 된다.

3D 합성곱의 연산 부담을 줄이기 위해 여러 아키텍처 전략을 사용할 수 있다. 작은 커널, 감소된 채널 폭(Channel Width), 공간 다운샘플링(Spatial Downsampling), 신중하게 선택된 시간적 스트라이드는 처리 요구량을 줄일 수 있다. 일부 아키텍처는 공간 및 시간적 특징 추출을 분리하기 위해 분해 합성곱(Factorized Convolution)을 사용하기도 한다. 이러한 접근 방식은 완전한 3차원 연산에 수반되는 계산 비용을 줄이면서 3차원 표현의 장점을 유지하는 것을 목표로 한다.

분해된 3D 합성곱(Factorized 3D Convolution)은 하나의 3차원 연산을 여러 개의 단순한 연산으로 분리한다. 일반적인 전략 중 하나는 공간 합성곱을 먼저 적용한 다음 시간 합성곱을 적용하는 것이다. 공간 연산은 개별 프레임 내부의 외형 특징을 추출하고, 시간 연산은 프레임 간 변화를 모델링한다. 이러한 분해 방식은 연산 요구량을 줄이고 공간 정보와 시간 정보 사이의 관계를 더욱 명시적으로 분리할 수 있다.

또 다른 접근 방식은 하나의 네트워크 블록 내부에서 공간 및 시간 합성곱 커널을 별도로 사용하는 것이다. 공간 합성곱은 높이와 너비를 처리하고, 시간 합성곱은 깊이 또는 시간 차원을 처리한다. 이러한 아키텍처는 공간 특징 추출과 시간 모델링 사이의 균형을 보다 유연하게 조정할 수 있다. 실제 효과는 작업의 특성, 입력 데이터의 차원적 특성, 사용 가능한 컴퓨팅 자원에 따라 달라진다.

R(2+1)D 아키텍처는 분해된 3차원 합성곱의 대표적인 사례이다. 이 아키텍처는 완전한 3D 합성곱을 공간 2D 합성곱과 시간 1D 합성곱의 연속적인 연산으로 대체한다. 이 두 연산 사이에는 중간 비선형 활성화 함수(Nonlinear Activation Function)가 도입된다. 이러한 구조는 일반적인 3D 합성곱과 비교하여 연산 비용을 줄이거나 재분배하면서 비선형 변환의 개수를 증가시켜 최적화를 개선할 수 있다.

또 다른 중요한 아키텍처는 일반적으로 I3D라고 불리는 인플레이티드 3D 합성곱 네트워크(Inflated 3D ConvNet)이다. 이 방식은 성공적인 2D 이미지 분류 아키텍처를 시간 차원으로 확장하여 2차원 합성곱 및 풀링 필터를 3차원으로 변환한다. 사전 학습된 2D 가중치는 이에 대응하는 3D 필터를 초기화하기 위해 확장할 수 있다. 이를 통해 모델은 이미지 기반 사전 학습의 장점을 활용하면서 비디오 데이터셋으로부터 시공간 표현(Spatiotemporal Representation)을 학습할 수 있다.

I3D는 비디오 인식을 위해 공간 이미지 표현과 시간 정보를 결합하는 방식의 가치를 보여주었다. 독립적으로 처리된 프레임에만 의존하는 대신, 네트워크는 짧은 비디오 구간에서 특징을 학습한다. 이를 통해 움직임, 객체 간 상호작용, 시간적 변화에 따라 의미가 결정되는 행동을 인식할 수 있다. 또한 이 아키텍처는 이후 효율적이고 확장 가능한 3D 비디오 모델 연구의 중요한 기반을 마련했다.

C3D 아키텍처는 비디오 특징 학습을 위해 설계된 또 다른 대표적인 3D CNN이다. 이 아키텍처는 네트워크 전반에 걸쳐 작은 3차원 합성곱 커널을 사용하여 국소적인 시공간 정보를 포착한다. 3차원 연산을 일관되게 적용함으로써 C3D는 움직임과 외형에 대한 계층적 표현을 학습한다. 이러한 표현은 비디오 분류, 행동 인식, 후속 비디오 이해 작업을 위한 특징 추출에 활용할 수 있다.

슬로우패스트 네트워크(SlowFast Network)는 비디오 인식을 위해 이중 경로 아키텍처(Dual-pathway Architecture)를 도입한다. 슬로우 경로(Slow Pathway)는 상대적으로 낮은 샘플링 빈도로 비디오 프레임을 처리하여 의미 정보와 공간적 외형을 포착한다. 패스트 경로(Fast Pathway)는 더 적은 수의 채널을 사용하면서 더 높은 샘플링 빈도로 프레임을 처리하여 빠르게 변화하는 움직임 정보를 포착한다. 두 경로 사이에는 측면 연결(Lateral Connection)을 통해 정보가 교환되며, 이를 통해 네트워크는 세밀한 시간 정보와 강력한 의미 표현을 결합할 수 있다.

슬로우패스트의 설계는 비디오 이해에 관한 중요한 관찰을 반영한다. 의미 정보는 상대적으로 천천히 변화하는 경우가 많은 반면, 움직임 정보는 연속적인 프레임 사이에서 빠르게 변화할 수 있다. 모든 정보를 동일한 시간 해상도로 처리하면 비효율적일 수 있다. 이중 경로 아키텍처는 외형 정보와 움직임 정보에 서로 다른 시간적 샘플링 속도와 연산 용량을 할당하여 이러한 문제를 해결한다.

3D CNN은 순환 신경망과 주의 메커니즘을 결합하여 사용할 수도 있다. 3D CNN은 먼저 비디오 클립에서 단기 시공간 특징을 추출하고, LSTM 또는 GRU는 클립 간의 장기적인 시간 의존성을 모델링할 수 있다. 이후 주의 메커니즘은 가장 관련성이 높은 프레임, 시간 구간 또는 공간 영역을 식별할 수 있다. 이러한 하이브리드 설계는 국소적인 움직임 인식과 장기적인 사건 이해를 모두 요구하는 애플리케이션에 유용하다.

비디오 행동 인식(Video Action Recognition)에서 3D CNN은 많은 인간 행동이 정적인 외형보다는 움직임에 의해 정의되기 때문에 특히 유용하다. 달리기, 점프, 던지기, 앉기, 물체 열기와 같은 활동은 시각적 구조가 시간에 따라 어떻게 변화하는지 이해해야 한다. 3D CNN은 연속적인 프레임에서 직접 움직임에 민감한 표현(Motion-sensitive Representation)을 학습하고 개별 이미지에서는 유사하게 보이는 행동을 구분할 수 있다.

비디오 분류 시스템은 일반적으로 긴 녹화 영상을 더 짧은 클립으로 분할한다. 각 클립은 고정된 개수의 샘플링된 프레임을 포함하며 3D CNN으로 처리된다. 생성된 특징 표현은 행동 범주를 예측하는 데 사용된다. 더 긴 녹화 영상의 경우 여러 클립에서 생성된 예측을 평균 풀링, 최대 풀링 또는 학습 가능한 시간적 집계 메커니즘을 통해 통합할 수 있다.

3D CNN은 비디오 사건 탐지(Video Event Detection)와 시간적 위치 추정(Temporal Localization)도 지원할 수 있다. 시스템은 전체 녹화 영상에 하나의 레이블을 부여하는 대신 특정 행동이 언제 시작되고 종료되는지를 식별해야 할 수 있다. 시공간 특징 맵(Spatiotemporal Feature Map)은 공간적 외형과 시간적 진행에 관한 정보를 제공한다. 탐지 헤드(Detection Head)는 이러한 표현을 사용하여 사건 범주와 시간적 경계를 추정할 수 있다.

체적 데이터의 시맨틱 세그멘테이션(Semantic Segmentation)에서 3D CNN은 3차원 체적 전체에 걸쳐 밀집된 예측(Dense Prediction)을 생성할 수 있다. 각 이미지 픽셀을 독립적으로 처리하는 대신 각 복셀(Voxel)에 예측 클래스 또는 확률 분포를 부여한다. 이는 해부학적 구조와 병리학적 영역이 여러 슬라이스에 걸쳐 확장되는 의료 애플리케이션에서 특히 중요하다. 3차원 세그멘테이션은 구조적 연속성을 보존하고 체적 형태 표현을 개선할 수 있다.

3D U-Net 아키텍처는 체적 세그멘테이션을 위한 잘 알려진 사례이다. 이 아키텍처는 기존 U-Net의 인코더-디코더 구조를 3차원으로 확장한다. 인코더는 공간 해상도를 점진적으로 감소시키면서 계층적인 체적 특징을 추출한다. 디코더는 업샘플링(Upsampling)과 스킵 연결(Skip Connection)을 사용하여 더 높은 해상도의 표현을 복원한다. 이러한 스킵 연결은 초기 계층의 세밀한 정보를 대응하는 디코더 단계로 전달하여 공간적 세부 정보를 보존하는 데 도움을 준다.

의료 영상 분석에서 3D U-Net과 관련 아키텍처는 장기 세그멘테이션, 종양 경계 추출, 병변 탐지, 해부학적 구조 분석에 활용된다. 전체 체적 또는 체적 패치를 처리하는 능력을 통해 인접한 슬라이스 간의 관계를 학습할 수 있다. 그러나 고해상도 의료 체적 전체를 대상으로 학습하려면 상당한 메모리가 필요할 수 있으므로 패치 기반 학습(Patch-based Training)과 중첩 추론(Overlapping Inference)이 일반적으로 사용된다.

패치 기반 처리는 대규모 체적 이미지를 더 작은 3차원 영역으로 분할하는 방식이다. 모델은 전체 체적 대신 이러한 패치를 사용하여 학습하므로 메모리 요구량을 줄이고 더 큰 학습 배치를 사용할 수 있다. 추론 과정에서는 서로 중첩되는 패치의 예측 결과를 결합하여 전체 체적을 복원할 수 있다. 관련 구조가 충분히 표현되고 패치 경계 부근의 예측이 일관성을 유지하도록 패치를 신중하게 선택하는 것이 중요하다.

3D CNN을 학습할 때는 데이터 준비와 정규화(Data Normalization)에 특히 주의해야 한다. 비디오 데이터셋은 서로 다른 프레임률, 해상도, 녹화 시간을 가질 수 있다. 프레임 샘플링과 공간 차원을 표준화하면 일관된 모델 입력을 구성하는 데 도움이 된다. 체적 데이터셋은 복셀 간격(Voxel Spacing), 슬라이스 두께, 물리적 좌표계가 서로 다를 수 있다. 따라서 모델이 의미 있는 3차원 관계를 학습하도록 리샘플링(Resampling)과 공간 정규화가 중요하다.

3D CNN의 데이터 증강(Data Augmentation)은 인접한 프레임이나 체적 슬라이스 사이의 관계를 보존해야 한다. 회전, 이동, 자르기, 크기 조정과 같은 공간 변환은 일반적으로 전체 클립이나 체적에 일관되게 적용해야 한다. 개별 프레임에 서로 무관한 변환을 적용하면 인위적인 움직임 패턴이 생성될 수 있으며, 의료 슬라이스에 일관되지 않은 변환을 적용하면 해부학적 연속성이 왜곡될 수 있다.

시간적 증강(Temporal Augmentation)은 비디오 애플리케이션에서 특히 중요하다. 무작위 시간적 자르기(Random Temporal Cropping), 프레임률 변화, 재생 속도 변경은 움직임 지속 시간과 녹화 조건의 차이에 대한 강건성을 개선할 수 있다. 그러나 증강 과정에서 대상 행동의 의미가 유지되어야 한다. 예를 들어 비디오 시퀀스를 역방향으로 재생하면 행동의 의미가 달라질 수 있으므로 일부 인식 작업에서는 시간적 역전(Temporal Reversal)을 적용하는 것이 적절하지 않을 수 있다.

손실 함수(Loss Function)의 선택은 애플리케이션에 따라 달라진다. 교차 엔트로피 손실(Cross-Entropy Loss)은 비디오 분류와 체적 세그멘테이션에 일반적으로 사용된다. 다이스 손실(Dice Loss)은 전경 영역이 체적의 작은 부분만 차지하는 의료 세그멘테이션에서 특히 유용하다. 결합 목적 함수(Combined Objective)는 복셀 수준 분류와 영역 수준 중첩을 모두 개선하기 위해 교차 엔트로피 손실과 다이스 손실을 통합할 수 있다. 모델이 연속적인 물리량이나 시간적 수량을 예측하는 경우에는 회귀 손실(Regression Loss)을 사용할 수 있다.

평가 지표(Evaluation Metric) 역시 3차원 데이터의 특성을 반영해야 한다. 비디오 분류에서는 일반적으로 Top-1 정확도, Top-5 정확도, 정밀도, 재현율, F1 점수를 사용한다. 행동 위치 추정(Action Localization)에는 시간적 교집합 대비 합집합(Temporal Intersection over Union)과 평균 정밀도 평균(Mean Average Precision)이 필요할 수 있다. 체적 세그멘테이션에서는 다이스 유사도 계수(Dice Similarity Coefficient), 체적 IoU(Volumetric IoU), 민감도(Sensitivity), 특이도(Specificity), 표면 거리 지표(Surface Distance Metric)를 자주 사용한다. 이러한 지표는 분류 품질과 공간적 정확도에 관한 상호 보완적인 정보를 제공한다.

3D CNN 평가에서 중요한 과제 중 하나는 연산 성능과 실제 시스템 성능 사이의 차이이다. 모델은 높은 정확도를 달성하더라도 지나치게 많은 GPU 메모리나 추론 시간을 요구할 수 있다. 비디오 애플리케이션에서는 초당 처리 프레임 수(Frames Per Second), 클립 지속 시간, 시간적 지연, 처리량(Throughput)을 고려해야 한다. 의료 애플리케이션에서는 체적 처리 시간, 메모리 사용량, 서로 다른 스캐너 및 영상 프로토콜에서의 세그멘테이션 품질을 고려해야 한다.

로보틱스와 피지컬 AI(Physical AI) 시스템에서 3D CNN은 비디오 스트림과 체적 센서를 활용한 인식을 지원할 수 있다. 로봇은 공간 구조를 파악하면서 사람, 객체, 기계 부품의 움직임을 이해해야 할 수 있다. 3차원 합성곱은 시각적 시퀀스에서 단기 움직임 패턴을 직접 포착할 수 있으며, 깊이 센서에서 입력되는 체적 정보는 3차원 기하 구조와 객체 형태에 관한 정보를 제공할 수 있다.

산업용 애플리케이션에는 체적 스캐닝을 활용한 결함 분석, 기계 부품의 움직임 모니터링, 생산 시스템에서 이동하는 객체의 자동 검사가 포함된다. 기존의 2D 이미지는 표면 외형을 보여줄 수 있지만 내부 구조의 결함이나 움직임에 따라 발생하는 이상 현상을 포착하지 못할 수 있다. 3차원 특징 추출은 깊이 또는 시간에 걸친 정보를 결합하여 검사 및 모니터링을 위한 더욱 포괄적인 표현을 제공할 수 있다.

이러한 장점에도 불구하고 3D CNN에는 한계가 존재한다. 일반적으로 동등한 2D CNN보다 연산 및 메모리 요구량이 높다. 또한 모델이 공간 및 시간 차원에 걸친 더 복잡한 관계를 학습해야 하므로 더 큰 학습 데이터셋이 필요할 수 있다. 사용 가능한 학습 데이터가 제한적인 경우에는 전이 학습, 사전 학습 백본(Pretrained Backbone), 강력한 정규화, 신중하게 설계된 증강 전략이 특히 중요하다.

배포 과정에서도 추가적인 엔지니어링 과제가 발생한다. 모든 엣지 가속기(Edge Accelerator)가 기존 2차원 연산과 동일한 효율성으로 3차원 합성곱을 지원하는 것은 아니다. 모델 변환, 연산자 호환성(Operator Compatibility), 텐서 메모리 레이아웃(Tensor Memory Layout), 추론 엔진 지원 여부를 검증해야 한다. 양자화(Quantization)와 혼합 정밀도 추론(Mixed-Precision Inference)은 자원 요구량을 줄일 수 있지만, 최적화 이후에도 수치적 정확도와 실제 작업 성능을 평가해야 한다.

2D CNN, 3D CNN, 하이브리드 아키텍처 중 어떤 방식을 선택할지는 대상 애플리케이션이 요구하는 정보에 따라 결정해야 한다. 개별 프레임의 외형 정보만으로 충분하다면 2D CNN이 더 효율적인 해결책을 제공할 수 있다. 국소적인 시간 관계나 체적 구조가 필수적이라면 3D CNN이 더 적합한 표현을 제공할 수 있다. 장기적인 시간 의존성까지 중요한 경우에는 3D 합성곱을 순환 또는 주의 기반 구성 요소와 결합하여 추가적인 이점을 얻을 수 있다.

궁극적으로 3D CNN은 합성곱 특징 추출을 2차원 공간 분석에서 3차원 시공간 및 체적 표현 학습으로 확장한다. 인접한 프레임이나 체적 슬라이스를 함께 처리하는 능력을 통해 움직임 패턴, 해부학적 연속성, 복잡한 3차원 구조를 인식할 수 있다. C3D, I3D, R(2+1)D, SlowFast, 3D U-Net과 같은 아키텍처를 통해 3차원 합성곱은 비디오 이해, 의료 영상 분석, 산업 검사, 고도화된 로봇 인식 시스템을 위한 중요한 기반 기술로 자리 잡았다.

## 15.04 Self Supervised Learning for CNNs

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Self-Supervised Learning (SSL) is a machine learning paradigm that enables neural networks to learn useful representations from unlabeled data by constructing supervisory signals directly from the data itself. In conventional supervised learning, Convolutional Neural Networks (CNNs) require manually annotated images with class labels, bounding boxes, or segmentation masks. However, collecting and annotating large-scale visual datasets can be expensive and time-consuming. Self-supervised learning addresses this limitation by designing pretext tasks that allow CNNs to learn meaningful visual features without requiring manually assigned labels.

The central idea of self-supervised learning is to transform an unlabeled learning problem into a supervised optimization process using automatically generated targets. Instead of asking human annotators to identify the content of every image, the training system creates learning objectives from the structure, relationships, or transformations of the input data. The network learns to predict these targets, encouraging its internal representations to capture visual patterns, semantic relationships, and structural information that can later support downstream tasks.

In CNN-based self-supervised learning, an encoder extracts feature representations from images, while a pretext objective evaluates whether those representations contain useful information. The encoder is typically implemented using a convolutional architecture such as ResNet, EfficientNet, or ConvNeXt. During pretraining, the network learns from large collections of unlabeled images. Afterward, the pretrained encoder can be transferred to classification, object detection, segmentation, or other visual recognition tasks.

One important distinction between self-supervised learning and unsupervised learning is the explicit construction of supervisory signals. Traditional unsupervised learning often focuses on discovering hidden structures through clustering, density estimation, or dimensionality reduction. Self-supervised learning creates specific prediction tasks from the input data. Although both approaches operate without manually supplied labels, self-supervised learning provides a more direct optimization objective for learning representations that are useful for subsequent tasks.

The quality of a self-supervised representation depends heavily on the design of its pretraining objective. A useful objective should encourage the CNN to learn features that remain informative across different image transformations, viewpoints, and contextual variations. At the same time, it should avoid allowing the network to solve the pretext task through superficial shortcuts that do not contribute to meaningful visual understanding. Designing appropriate learning signals is therefore one of the central challenges in self-supervised representation learning.

Contrastive learning is one of the most influential approaches to self-supervised learning for CNNs. It trains an encoder to produce similar representations for different augmented views of the same original image while encouraging representations of unrelated images to remain distinguishable. This approach assumes that different transformations of the same image preserve important semantic information. Consequently, the network learns representations that are less dependent on superficial visual differences.

A contrastive learning pipeline typically begins by selecting an image and generating two independent augmented views. These views may include random cropping, resizing, color distortion, Gaussian blur, and horizontal flipping. Both views are passed through the same CNN encoder, producing feature representations. A projection head then maps these representations into an embedding space where a contrastive objective measures the similarity between corresponding and unrelated samples.

The InfoNCE loss is commonly used to optimize contrastive representation learning. It increases the similarity between positive pairs while reducing the similarity between negative pairs. A positive pair consists of two augmented views derived from the same original image, whereas negative pairs usually originate from different images. The loss encourages the model to distinguish semantically related observations from unrelated samples while learning representations that capture stable visual characteristics.

SimCLR is a well-known contrastive learning framework that demonstrates how effective representation learning can be achieved through carefully designed image augmentations and large-scale training. It uses a CNN encoder, a nonlinear projection head, and the normalized temperature-scaled cross-entropy loss. The projection head is primarily used during pretraining, while the encoder representation is generally retained for downstream tasks. SimCLR also demonstrates that augmentation quality and batch size can substantially influence contrastive learning performance.

One challenge in contrastive learning is the dependence on negative samples. The model must distinguish positive pairs from a collection of negative examples. Larger negative sets can improve the learning signal, but they may require large batch sizes and substantial GPU memory. Furthermore, some negative samples may actually contain semantically similar objects or scenes. Treating these examples as entirely unrelated can introduce false-negative problems and negatively affect representation quality.

MoCo, or Momentum Contrast, addresses the need for large negative sample sets through a momentum-based encoder and a memory queue. Instead of requiring all negative samples to exist within a single large batch, MoCo maintains a queue of previously computed representations. A momentum encoder generates consistent keys that are gradually updated using the parameters of the primary encoder. This design enables contrastive learning with a large and relatively stable set of negative examples while reducing the need for extremely large training batches.

BYOL, or Bootstrap Your Own Latent, introduces a different approach by learning representations without explicitly using negative pairs. It employs an online network and a target network, where the online network predicts the representation generated by the target network from another augmented view of the same image. The target network is updated through an exponential moving average of the online network parameters. This asymmetric architecture helps prevent representation collapse and demonstrates that useful self-supervised features can be learned without conventional negative sampling.

SimSiam is another self-supervised framework that avoids explicit negative examples and momentum-based target updates. It uses two branches that process different augmented views of the same image. One branch includes a prediction module, while the other provides a stop-gradient target representation. The stop-gradient operation is essential because it prevents both branches from following an identical optimization path that could lead to representation collapse. SimSiam demonstrates that relatively simple architectural mechanisms can support effective self-supervised learning.

Clustering-based self-supervised learning provides another strategy for learning visual representations. Instead of directly comparing individual image pairs, the model groups feature representations into clusters and uses the resulting assignments as pseudo-labels. The CNN is trained to predict these assignments, encouraging similar visual structures to develop related representations. As the encoder improves, clustering assignments can be updated iteratively to provide progressively more informative training targets.

DeepCluster is an influential example of clustering-based representation learning. It alternates between extracting image features, clustering those features, and training the CNN to predict the resulting cluster assignments. This process enables the network to organize visual information without manually annotated categories. Although the clusters do not necessarily correspond to human-defined semantic classes, they can capture useful visual structures and improve downstream recognition performance.

SwAV, or Swapping Assignments between Views, extends clustering-based learning by comparing the cluster assignments of different augmented views of the same image. Rather than requiring direct comparison of all feature vectors, it encourages the network to produce consistent cluster assignments across transformations. This approach combines aspects of contrastive and clustering-based learning while avoiding the need for explicit negative pairs. It can also support efficient large-scale training through distributed clustering mechanisms.

Another important category of self-supervised learning uses predictive tasks based on image structure. The network may be trained to reconstruct missing image regions, predict the relative positions of image patches, or recover information that has been deliberately removed. These tasks encourage CNNs to learn local structures, object boundaries, textures, and relationships between different image regions. Such objectives can be particularly useful when the downstream task depends on detailed spatial information.

Image inpainting is a representative reconstruction-based pretext task. During training, a portion of an image is masked or removed, and the network attempts to reconstruct the missing content using the surrounding visual context. This requires the CNN to learn relationships between local regions and broader image structures. Although pixel-level reconstruction does not always guarantee strong semantic representations, it can provide useful initialization for tasks involving spatial structure and visual completion.

Context prediction is another approach in which the network learns to predict the spatial relationship between image patches. For example, a CNN may receive one image patch and determine the relative position of another patch extracted from the same image. This encourages the model to understand object arrangements and spatial organization. However, context prediction tasks must be carefully designed because the network may exploit low-level visual continuity rather than learning meaningful object-level relationships.

Rotation prediction provides a simple self-supervised objective in which an image is transformed by a predefined rotation angle and the network predicts which transformation was applied. This task encourages the CNN to learn orientation-sensitive visual features and structural information. However, its effectiveness depends on the characteristics of the dataset. Some images contain orientation-independent structures, while others may include objects whose natural orientation is strongly related to their semantic category.

Jigsaw puzzle prediction is another historical pretext task. An image is divided into multiple patches, and the network learns to identify their original spatial arrangement after the patches have been shuffled. This encourages the CNN to understand relationships between different image regions. The approach can promote structural feature learning, although modern contrastive and predictive methods have generally become more influential for large-scale visual representation learning.

Masked image modeling has become an important direction in modern self-supervised learning. The training process masks selected portions of an input image and requires the model to predict information about the missing regions. In CNN-based systems, this may involve reconstructing pixel values, predicting latent feature representations, or recovering encoded visual information. The objective encourages the encoder to learn contextual relationships between visible and missing regions.

Although masked image modeling is strongly associated with Vision Transformers, it can also be adapted to convolutional architectures. CNN encoders naturally capture local spatial relationships through convolutional operations. Masking strategies can be designed at the pixel, patch, or feature-map level. A decoder or prediction head then reconstructs the missing information or predicts target representations. The design must balance reconstruction difficulty with the need to learn useful semantic features rather than merely reproducing local textures.

DINO and related self-distillation approaches demonstrate another important direction in self-supervised visual learning. These methods train a student network to match the output distribution of a teacher network across different augmented views of the same image. The teacher is commonly updated through an exponential moving average of the student parameters. By encouraging consistency across views, the model can develop meaningful visual representations and discover object-related structures without explicit human annotations.

Self-supervised learning also supports dense visual representation learning, which is particularly important for CNN applications involving segmentation and localization. Instead of focusing exclusively on a single global image embedding, dense approaches preserve spatial feature information across different image regions. Pixel-level or region-level correspondence objectives can encourage the network to identify similar structures across transformed views, different images, or multiple observations of the same scene.

Transfer learning is one of the most important practical benefits of self-supervised CNN pretraining. Once an encoder has learned useful representations from a large unlabeled dataset, its parameters can initialize a model for a downstream supervised task. The pretrained network may be used as a fixed feature extractor or fine-tuned using a smaller labeled dataset. This approach can reduce annotation requirements and improve generalization when labeled training data is limited.

In classification tasks, a pretrained self-supervised encoder can be connected to a new classification head and fine-tuned using available category labels. In object detection, its convolutional features can initialize the backbone of a detection architecture. In semantic segmentation, spatial feature representations can support dense pixel-level predictions. The transfer effectiveness depends on the similarity between the pretraining data and the downstream domain, as well as the quality of the learned representations.

The choice of image augmentations is particularly important in self-supervised CNN training. Random cropping, resizing, color jittering, blur, and geometric transformations can help the network learn features that remain stable under changes in visual appearance. However, augmentations must preserve information relevant to the intended downstream tasks. Excessive cropping may remove important objects, while aggressive color transformations may eliminate meaningful information in industrial inspection or medical imaging applications.

Dataset diversity also plays a major role in self-supervised learning. Large and diverse image collections expose the CNN to different objects, textures, lighting conditions, viewpoints, and environmental variations. This diversity can improve the generality of the learned representations. However, a large dataset does not automatically guarantee good performance. Duplicate images, strong domain imbalance, low-quality samples, and systematic biases can influence the learned feature distribution.

Training self-supervised CNNs often requires substantial computational resources, especially when contrastive learning uses large batches or when pretraining is performed on millions of images. Efficient implementations may use mixed-precision training, distributed data parallelism, optimized data loading, and memory-efficient feature storage. Momentum encoders, feature queues, and carefully designed batch construction strategies can further improve training efficiency.

The evaluation of self-supervised representations should distinguish between pretraining performance and downstream task performance. A common evaluation method is linear probing, in which the pretrained encoder is frozen and a simple linear classifier is trained on top of its features. This measures how much useful semantic information is already present in the learned representation. Fine-tuning evaluation allows all or part of the encoder to adapt to the downstream dataset and measures the practical transferability of the pretrained model.

Few-shot learning provides another useful evaluation setting. In this scenario, only a small number of labeled examples are available for each target category. A strong self-supervised representation should allow a classifier to generalize from limited supervision. Performance in few-shot classification, low-label detection, and low-label segmentation can demonstrate the practical value of self-supervised pretraining beyond conventional full-data evaluation.

Self-supervised learning also introduces several limitations. The quality of learned representations depends on the pretext objective, augmentation strategy, dataset composition, and training procedure. A network may learn shortcuts that solve the pretext task without developing the intended semantic understanding. Furthermore, self-supervised pretraining can be computationally expensive, and improvements in downstream performance are not guaranteed for every dataset or architecture.

In industrial computer vision, self-supervised learning is particularly valuable because large collections of unlabeled production images are often available, while detailed defect annotations may be limited or expensive. A CNN can first learn general representations from normal production images and then be adapted to defect classification, surface inspection, or anomaly detection. This approach can reduce dependence on extensive manual annotation and support adaptation to changing manufacturing conditions.

For robotic perception and Physical AI systems, self-supervised learning provides opportunities to exploit continuous visual observations collected during operation. Robots can learn visual representations from camera streams without requiring every frame to be manually labeled. These representations can support object recognition, scene understanding, visual navigation, manipulation, and environmental monitoring. When combined with temporal learning, self-supervised methods can also capture relationships between consecutive observations and changes in the physical environment.

In medical imaging, self-supervised learning can reduce the dependence on expensive expert annotations. Large collections of medical scans may contain useful anatomical and structural information even when diagnostic labels are unavailable. A CNN can learn representations from these unlabeled images and subsequently be fine-tuned for organ segmentation, lesion detection, or disease classification. However, clinical deployment requires careful validation because learned representations may reflect scanner-specific characteristics or acquisition biases rather than clinically meaningful patterns.

The integration of self-supervised learning into practical CNN pipelines requires a systematic workflow. The pretraining dataset should be selected according to the target visual domain, and the learning objective should reflect the type of information required by downstream tasks. After pretraining, the encoder should be evaluated using linear probing and fine-tuning experiments. The resulting model should then be compared against supervised baselines using consistent datasets, evaluation metrics, and computational measurements.

Ultimately, self-supervised learning changes how CNNs acquire visual knowledge by reducing dependence on manually annotated training data. Through contrastive learning, clustering, reconstruction, masked prediction, and self-distillation, convolutional networks can learn meaningful feature representations directly from large collections of unlabeled images. These pretrained representations provide a foundation for efficient transfer learning, improved data utilization, and scalable visual intelligence across classification, detection, segmentation, industrial inspection, medical imaging, and robotic perception systems.

자기지도 학습(Self-Supervised Learning, SSL)은 데이터 자체로부터 직접 지도 신호(Supervisory Signal)를 구성하여 레이블이 없는 데이터에서 유용한 표현(Representation)을 학습할 수 있도록 하는 머신러닝 학습 패러다임이다. 기존 지도 학습(Supervised Learning)에서는 합성곱 신경망(Convolutional Neural Network, CNN)을 학습하기 위해 클래스 레이블(Class Label), 바운딩 박스(Bounding Box), 세그멘테이션 마스크(Segmentation Mask)와 같이 사람이 직접 주석을 작성한 이미지가 필요하다. 그러나 대규모 시각 데이터셋을 수집하고 주석을 작성하는 작업은 비용과 시간이 많이 소요된다. 자기지도 학습은 사람이 직접 레이블을 지정하지 않고도 CNN이 의미 있는 시각적 특징을 학습할 수 있도록 사전 과제(Pretext Task)를 설계하여 이러한 한계를 해결한다.

자기지도 학습의 핵심 개념은 레이블이 없는 학습 문제를 데이터 자체에서 자동으로 생성한 목표를 사용하는 지도 최적화 과정으로 변환하는 것이다. 사람에게 모든 이미지의 내용을 식별하도록 요청하는 대신, 학습 시스템은 입력 데이터의 구조, 관계 또는 변환으로부터 학습 목표를 생성한다. 네트워크는 이러한 목표를 예측하도록 학습하며, 이를 통해 내부 표현이 시각적 패턴, 의미적 관계, 구조적 정보를 포착하도록 유도한다. 이렇게 학습된 표현은 이후 다양한 하위 작업(Downstream Task)을 지원할 수 있다.

CNN 기반 자기지도 학습에서는 인코더(Encoder)가 이미지로부터 특징 표현을 추출하고, 사전 학습 목적 함수(Pretraining Objective)는 해당 표현에 유용한 정보가 포함되어 있는지를 평가한다. 인코더는 일반적으로 ResNet, EfficientNet, ConvNeXt와 같은 합성곱 아키텍처로 구현된다. 사전 학습 과정에서 네트워크는 레이블이 없는 대규모 이미지 컬렉션을 활용하여 학습한다. 이후 사전 학습된 인코더는 이미지 분류, 객체 탐지, 세그멘테이션 또는 기타 시각적 인식 작업으로 전이할 수 있다.

자기지도 학습과 비지도 학습(Unsupervised Learning)의 중요한 차이점 중 하나는 지도 신호를 명시적으로 구성한다는 점이다. 전통적인 비지도 학습은 군집화(Clustering), 밀도 추정(Density Estimation), 차원 축소(Dimensionality Reduction) 등을 통해 숨겨진 구조를 발견하는 데 집중하는 경우가 많다. 자기지도 학습은 입력 데이터로부터 구체적인 예측 과제를 생성한다. 두 접근 방식 모두 사람이 직접 제공한 레이블 없이 작동하지만, 자기지도 학습은 후속 작업에 유용한 표현을 학습하기 위해 보다 직접적인 최적화 목표를 제공한다.

자기지도 학습에서 표현의 품질은 사전 학습 목적 함수의 설계에 크게 좌우된다. 유용한 목적 함수는 서로 다른 이미지 변환, 관점, 문맥적 변화에서도 정보를 유지하는 특징을 CNN이 학습하도록 유도해야 한다. 동시에 네트워크가 의미 있는 시각적 이해에 기여하지 않는 피상적인 지름길(Shortcut)을 통해 사전 과제를 해결하지 못하도록 해야 한다. 따라서 적절한 학습 신호를 설계하는 것은 자기지도 표현 학습(Self-Supervised Representation Learning)의 핵심 과제 중 하나이다.

대조 학습(Contrastive Learning)은 CNN을 위한 자기지도 학습에서 가장 영향력 있는 접근 방식 중 하나이다. 대조 학습은 동일한 원본 이미지에서 생성된 서로 다른 증강 뷰(Augmented View)에 대해 인코더가 유사한 표현을 생성하도록 학습하는 동시에, 서로 관련이 없는 이미지의 표현은 구별되도록 유도한다. 이 접근 방식은 동일한 이미지에 적용된 서로 다른 변환이 중요한 의미 정보를 보존한다는 가정에 기반한다. 결과적으로 네트워크는 피상적인 시각적 차이에 대한 의존도가 낮은 표현을 학습한다.

대조 학습 파이프라인(Contrastive Learning Pipeline)은 일반적으로 하나의 이미지를 선택하고 두 개의 독립적인 증강 뷰를 생성하는 과정으로 시작한다. 이러한 뷰에는 무작위 자르기(Random Cropping), 크기 조정(Resizing), 색상 왜곡(Color Distortion), 가우시안 블러(Gaussian Blur), 수평 뒤집기(Horizontal Flipping) 등이 포함될 수 있다. 두 뷰는 동일한 CNN 인코더를 통과하여 특징 표현을 생성한다. 이후 투영 헤드(Projection Head)는 이러한 표현을 임베딩 공간(Embedding Space)으로 변환하며, 대조 목적 함수는 서로 대응하는 샘플과 관련이 없는 샘플 사이의 유사도를 측정한다.

InfoNCE 손실(InfoNCE Loss)은 대조 표현 학습(Contrastive Representation Learning)을 최적화하는 데 일반적으로 사용된다. 이 손실 함수는 양성 쌍(Positive Pair) 사이의 유사도를 높이는 동시에 음성 쌍(Negative Pair) 사이의 유사도를 낮춘다. 양성 쌍은 동일한 원본 이미지에서 생성된 두 개의 증강 뷰로 구성되며, 음성 쌍은 일반적으로 서로 다른 이미지에서 생성된다. 이 손실 함수는 모델이 의미적으로 관련된 관측 정보와 관련이 없는 샘플을 구분하면서 안정적인 시각적 특성을 포착하는 표현을 학습하도록 유도한다.

SimCLR은 잘 알려진 대조 학습 프레임워크로, 신중하게 설계된 이미지 증강과 대규모 학습을 통해 효과적인 표현 학습이 가능하다는 것을 보여준다. 이 프레임워크는 CNN 인코더, 비선형 투영 헤드(Nonlinear Projection Head), 정규화된 온도 조정 교차 엔트로피 손실(Normalized Temperature-scaled Cross-Entropy Loss)을 사용한다. 투영 헤드는 주로 사전 학습 과정에서 사용되며, 이후 하위 작업에서는 일반적으로 인코더의 특징 표현을 활용한다. 또한 SimCLR은 증강의 품질과 배치 크기(Batch Size)가 대조 학습 성능에 상당한 영향을 미칠 수 있음을 보여준다.

대조 학습의 한 가지 과제는 음성 샘플에 대한 의존성이다. 모델은 양성 쌍을 다수의 음성 예제와 구분해야 한다. 음성 샘플 집합이 커지면 학습 신호가 개선될 수 있지만, 이를 위해서는 큰 배치 크기와 상당한 GPU 메모리가 필요할 수 있다. 또한 일부 음성 샘플은 실제로 의미적으로 유사한 객체나 장면을 포함할 수 있다. 이러한 예제를 완전히 관련이 없는 것으로 취급하면 거짓 음성(False Negative) 문제가 발생하여 표현 품질에 부정적인 영향을 미칠 수 있다.

MoCo(Momentum Contrast)는 모멘텀 기반 인코더(Momentum-based Encoder)와 메모리 큐(Memory Queue)를 사용하여 대규모 음성 샘플 집합의 필요성을 해결한다. 모든 음성 샘플을 하나의 대규모 배치에 포함하는 대신, MoCo는 이전에 계산된 표현을 메모리 큐에 유지한다. 모멘텀 인코더는 주 인코더의 파라미터를 사용하여 점진적으로 갱신되는 일관된 키(Key) 표현을 생성한다. 이러한 설계를 통해 매우 큰 학습 배치에 대한 의존도를 줄이면서 크고 상대적으로 안정적인 음성 샘플 집합을 활용한 대조 학습이 가능하다.

BYOL(Bootstrap Your Own Latent)은 음성 쌍을 명시적으로 사용하지 않고 표현을 학습하는 다른 접근 방식을 도입한다. 이 방식은 온라인 네트워크(Online Network)와 타깃 네트워크(Target Network)를 사용한다. 온라인 네트워크는 동일한 이미지의 다른 증강 뷰에서 타깃 네트워크가 생성한 표현을 예측한다. 타깃 네트워크는 온라인 네트워크 파라미터의 지수 이동 평균(Exponential Moving Average)을 통해 갱신된다. 이러한 비대칭 아키텍처(Asymmetric Architecture)는 표현 붕괴(Representation Collapse)를 방지하는 데 도움을 주며, 기존의 음성 샘플링 없이도 유용한 자기지도 특징을 학습할 수 있음을 보여준다.

SimSiam은 명시적인 음성 예제와 모멘텀 기반 타깃 갱신을 모두 사용하지 않는 또 다른 자기지도 학습 프레임워크이다. 이 방식은 동일한 이미지에서 생성된 서로 다른 증강 뷰를 처리하는 두 개의 분기를 사용한다. 한 분기에는 예측 모듈(Prediction Module)이 포함되고, 다른 분기는 기울기 차단 타깃(Stop-gradient Target) 표현을 제공한다. 기울기 차단 연산은 두 분기가 동일한 최적화 경로를 따라가면서 표현 붕괴가 발생하는 것을 방지하기 때문에 필수적이다. SimSiam은 비교적 단순한 아키텍처 메커니즘으로도 효과적인 자기지도 학습이 가능하다는 것을 보여준다.

군집화 기반 자기지도 학습(Clustering-based Self-Supervised Learning)은 시각적 표현을 학습하기 위한 또 다른 전략을 제공한다. 개별 이미지 쌍을 직접 비교하는 대신, 모델은 특징 표현을 여러 군집으로 그룹화하고 그 결과로 생성된 할당을 의사 레이블(Pseudo-label)로 사용한다. CNN은 이러한 군집 할당을 예측하도록 학습되며, 이를 통해 유사한 시각 구조가 서로 관련된 표현을 형성하도록 유도한다. 인코더의 성능이 개선됨에 따라 군집 할당을 반복적으로 갱신하여 점차 더 유용한 학습 목표를 제공할 수 있다.

DeepCluster는 군집화 기반 표현 학습의 영향력 있는 사례이다. 이 방식은 이미지 특징 추출, 특징 군집화, 생성된 군집 할당 예측을 위한 CNN 학습 과정을 반복한다. 이를 통해 네트워크는 사람이 직접 주석을 작성한 범주 없이 시각 정보를 구조화할 수 있다. 군집이 반드시 사람이 정의한 의미적 클래스와 일치하는 것은 아니지만, 유용한 시각적 구조를 포착하고 후속 인식 성능을 개선할 수 있다.

SwAV(Swapping Assignments between Views)는 동일한 이미지의 서로 다른 증강 뷰에 대한 군집 할당을 비교하여 군집화 기반 학습을 확장한다. 모든 특징 벡터를 직접 비교하는 대신, 서로 다른 변환을 적용한 이미지에서 네트워크가 일관된 군집 할당을 생성하도록 유도한다. 이 접근 방식은 대조 학습과 군집화 기반 학습의 특성을 결합하면서 명시적인 음성 쌍을 필요로 하지 않는다. 또한 분산 군집화 메커니즘을 통해 효율적인 대규모 학습을 지원할 수 있다.

자기지도 학습의 또 다른 중요한 범주는 이미지 구조를 기반으로 한 예측 과제를 사용하는 방식이다. 네트워크는 이미지의 누락된 영역을 복원하거나, 이미지 패치의 상대적 위치를 예측하거나, 의도적으로 제거된 정보를 복구하도록 학습할 수 있다. 이러한 과제는 CNN이 국소적인 구조, 객체 경계, 텍스처, 서로 다른 이미지 영역 사이의 관계를 학습하도록 유도한다. 이러한 목적 함수는 후속 작업에서 세밀한 공간 정보가 중요한 경우 특히 유용할 수 있다.

이미지 인페인팅(Image Inpainting)은 복원 기반 사전 과제(Reconstruction-based Pretext Task)의 대표적인 사례이다. 학습 과정에서 이미지의 일부 영역을 마스킹하거나 제거한 후, 네트워크는 주변의 시각적 문맥을 사용하여 누락된 내용을 복원하려고 시도한다. 이를 위해 CNN은 국소 영역과 더 넓은 이미지 구조 사이의 관계를 학습해야 한다. 픽셀 수준 복원이 항상 강력한 의미적 표현을 보장하는 것은 아니지만, 공간 구조와 시각적 완성이 중요한 작업을 위한 유용한 초기화를 제공할 수 있다.

문맥 예측(Context Prediction)은 이미지 패치 사이의 공간적 관계를 예측하도록 네트워크를 학습시키는 또 다른 접근 방식이다. 예를 들어 CNN은 하나의 이미지 패치를 입력받고 동일한 이미지에서 추출된 다른 패치가 상대적으로 어느 위치에 있는지 판단할 수 있다. 이를 통해 모델은 객체의 배열과 공간적 구성을 이해하도록 유도된다. 그러나 네트워크가 의미 있는 객체 수준의 관계를 학습하는 대신 저수준의 시각적 연속성에 의존할 수 있으므로 문맥 예측 과제를 신중하게 설계해야 한다.

회전 예측(Rotation Prediction)은 이미지에 미리 정의된 회전 각도를 적용한 후 네트워크가 어떤 변환이 적용되었는지 예측하도록 하는 간단한 자기지도 목적 함수이다. 이 과제는 CNN이 방향에 민감한 시각적 특징과 구조적 정보를 학습하도록 유도한다. 그러나 그 효과는 데이터셋의 특성에 따라 달라진다. 일부 이미지는 방향과 무관한 구조를 포함하는 반면, 다른 이미지는 객체의 자연스러운 방향이 의미적 범주와 밀접하게 관련되어 있을 수 있다.

직소 퍼즐 예측(Jigsaw Puzzle Prediction)은 역사적으로 사용된 또 다른 사전 과제이다. 이미지를 여러 패치로 분할한 후 패치의 순서를 무작위로 섞고, 네트워크가 원래의 공간적 배열을 식별하도록 학습한다. 이를 통해 CNN은 서로 다른 이미지 영역 사이의 관계를 이해하도록 유도된다. 이 접근 방식은 구조적 특징 학습을 촉진할 수 있지만, 대규모 시각 표현 학습에서는 현대적인 대조 학습과 예측 기반 방법이 일반적으로 더 큰 영향력을 갖게 되었다.

마스크 이미지 모델링(Masked Image Modeling)은 현대 자기지도 학습에서 중요한 방향으로 자리 잡았다. 학습 과정에서 입력 이미지의 일부 영역을 마스킹하고, 모델은 누락된 영역에 대한 정보를 예측해야 한다. CNN 기반 시스템에서는 픽셀 값을 복원하거나 잠재 특징 표현(Latent Feature Representation)을 예측하거나 인코딩된 시각 정보를 복구하는 방식으로 구현할 수 있다. 이러한 목적 함수는 인코더가 관측 가능한 영역과 누락된 영역 사이의 문맥적 관계를 학습하도록 유도한다.

마스크 이미지 모델링은 비전 트랜스포머(Vision Transformer)와 밀접하게 관련되어 있지만, 합성곱 아키텍처에도 적용할 수 있다. CNN 인코더는 합성곱 연산을 통해 국소적인 공간 관계를 자연스럽게 포착한다. 마스킹 전략은 픽셀, 패치 또는 특징 맵 수준에서 설계할 수 있다. 이후 디코더(Decoder) 또는 예측 헤드(Prediction Head)가 누락된 정보를 복원하거나 타깃 표현을 예측한다. 이때 단순히 국소 텍스처를 재현하는 것이 아니라 유용한 의미적 특징을 학습하도록 복원 난이도와 학습 목표 사이의 균형을 유지해야 한다.

DINO와 관련 자기증류(Self-distillation) 접근 방식은 자기지도 시각 학습의 또 다른 중요한 방향을 보여준다. 이러한 방법은 동일한 이미지에 서로 다른 증강 뷰를 적용한 결과에 대해 학생 네트워크(Student Network)가 교사 네트워크(Teacher Network)의 출력 분포를 일치시키도록 학습한다. 교사 네트워크는 일반적으로 학생 네트워크 파라미터의 지수 이동 평균을 통해 갱신된다. 뷰 간 일관성을 유도함으로써 모델은 명시적인 사람의 주석 없이도 의미 있는 시각적 표현을 형성하고 객체와 관련된 구조를 발견할 수 있다.

자기지도 학습은 세그멘테이션과 위치 추정에 사용되는 CNN 애플리케이션에서 특히 중요한 밀집 시각 표현(Dense Visual Representation) 학습도 지원한다. 전역 이미지 임베딩(Global Image Embedding) 하나에만 집중하는 대신, 밀집 표현 접근 방식은 서로 다른 이미지 영역에 걸친 공간적 특징 정보를 보존한다. 픽셀 수준 또는 영역 수준의 대응 관계(Correspondence) 목적 함수는 변환된 뷰, 서로 다른 이미지 또는 동일한 장면에 대한 여러 관측 정보 사이에서 유사한 구조를 식별하도록 네트워크를 유도한다.

전이 학습(Transfer Learning)은 자기지도 CNN 사전 학습의 가장 중요한 실용적 장점 중 하나이다. 인코더가 레이블이 없는 대규모 데이터셋에서 유용한 표현을 학습하면, 해당 파라미터를 후속 지도 학습 작업의 모델 초기값으로 사용할 수 있다. 사전 학습된 네트워크는 고정된 특징 추출기(Fixed Feature Extractor)로 사용하거나 더 작은 레이블 데이터셋을 활용하여 미세 조정(Fine-tuning)할 수 있다. 이러한 접근 방식은 주석 작성 요구량을 줄이고 레이블이 지정된 학습 데이터가 제한적인 환경에서 일반화 성능을 개선할 수 있다.

분류 작업에서는 사전 학습된 자기지도 인코더에 새로운 분류 헤드(Classification Head)를 연결하고 사용 가능한 범주 레이블을 활용하여 미세 조정할 수 있다. 객체 탐지에서는 해당 합성곱 특징을 탐지 아키텍처의 백본 초기화에 사용할 수 있다. 시맨틱 세그멘테이션에서는 공간 특징 표현이 픽셀 수준의 밀집 예측을 지원할 수 있다. 전이 효과는 사전 학습 데이터와 후속 작업 도메인 사이의 유사성, 그리고 학습된 표현의 품질에 따라 달라진다.

이미지 증강(Image Augmentation)의 선택은 자기지도 CNN 학습에서 특히 중요하다. 무작위 자르기, 크기 조정, 색상 변화, 블러, 기하학적 변환은 시각적 외형의 변화에도 안정적으로 유지되는 특징을 학습하도록 도울 수 있다. 그러나 증강은 대상 후속 작업과 관련된 정보를 보존해야 한다. 지나치게 많은 자르기는 중요한 객체를 제거할 수 있으며, 강한 색상 변환은 산업 검사나 의료 영상 애플리케이션에서 의미 있는 정보를 제거할 수 있다.

데이터셋의 다양성 역시 자기지도 학습에서 중요한 역할을 한다. 크고 다양한 이미지 컬렉션은 CNN이 서로 다른 객체, 텍스처, 조명 조건, 시점, 환경적 변화에 노출되도록 한다. 이러한 다양성은 학습된 표현의 일반성을 향상할 수 있다. 그러나 데이터셋의 크기가 크다고 해서 자동으로 좋은 성능이 보장되는 것은 아니다. 중복 이미지, 심한 도메인 불균형, 낮은 품질의 샘플, 체계적인 편향은 학습된 특징 분포에 영향을 미칠 수 있다.

자기지도 CNN 학습에는 상당한 연산 자원이 필요한 경우가 많으며, 특히 대조 학습에서 대규모 배치를 사용하거나 수백만 장의 이미지로 사전 학습을 수행할 때 이러한 요구가 커진다. 효율적인 구현에서는 혼합 정밀도 학습(Mixed-Precision Training), 분산 데이터 병렬 처리(Distributed Data Parallelism), 최적화된 데이터 로딩(Data Loading), 메모리 효율적인 특징 저장을 사용할 수 있다. 모멘텀 인코더, 특징 큐, 신중하게 설계된 배치 구성 전략은 학습 효율성을 추가적으로 개선할 수 있다.

자기지도 표현의 평가는 사전 학습 성능과 후속 작업 성능을 구분해야 한다. 일반적인 평가 방법 중 하나는 선형 프로빙(Linear Probing)이다. 이 방식에서는 사전 학습된 인코더를 고정하고 해당 특징 위에 간단한 선형 분류기를 학습한다. 이를 통해 학습된 표현에 얼마나 많은 유용한 의미 정보가 이미 포함되어 있는지를 측정할 수 있다. 미세 조정 평가는 인코더의 전체 또는 일부가 후속 데이터셋에 적응하도록 허용하며, 사전 학습된 모델의 실제 전이 가능성을 측정한다.

퓨샷 학습(Few-shot Learning)은 또 다른 유용한 평가 환경을 제공한다. 이 방식에서는 대상 범주마다 소수의 레이블이 지정된 예제만 사용할 수 있다. 강력한 자기지도 표현은 제한적인 지도 정보만으로도 분류기가 일반화할 수 있도록 해야 한다. 퓨샷 분류, 소량 레이블 객체 탐지(Low-label Detection), 소량 레이블 세그멘테이션에서의 성능은 기존의 전체 데이터 기반 평가를 넘어 자기지도 사전 학습의 실용적 가치를 보여줄 수 있다.

자기지도 학습에는 몇 가지 한계도 존재한다. 학습된 표현의 품질은 사전 과제의 목적 함수, 증강 전략, 데이터셋 구성, 학습 절차에 따라 달라진다. 네트워크는 의도한 의미적 이해를 형성하지 않고도 사전 과제를 해결하는 지름길을 학습할 수 있다. 또한 자기지도 사전 학습은 연산 비용이 많이 들 수 있으며, 모든 데이터셋이나 아키텍처에서 후속 작업 성능 개선이 보장되는 것은 아니다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 자기지도 학습은 특히 가치가 높다. 대규모 생산 이미지 컬렉션은 확보할 수 있지만, 상세한 결함 주석은 제한적이거나 비용이 많이 드는 경우가 많기 때문이다. CNN은 먼저 정상적인 생산 이미지로부터 일반적인 표현을 학습한 다음 결함 분류, 표면 검사, 이상 탐지(Anomaly Detection)에 맞게 조정할 수 있다. 이러한 접근 방식은 광범위한 수동 주석에 대한 의존도를 줄이고 변화하는 제조 환경에 대한 적응을 지원할 수 있다.

로봇 인식(Robotic Perception)과 피지컬 AI(Physical AI) 시스템에서 자기지도 학습은 실제 작동 중에 수집되는 연속적인 시각 관측 정보를 활용할 수 있는 기회를 제공한다. 로봇은 모든 프레임에 수동으로 레이블을 지정하지 않고도 카메라 스트림에서 시각적 표현을 학습할 수 있다. 이러한 표현은 객체 인식, 장면 이해, 시각적 내비게이션, 조작, 환경 모니터링을 지원할 수 있다. 시간적 학습과 결합하면 연속적인 관측 정보 사이의 관계와 물리적 환경의 변화를 포착할 수도 있다.

의료 영상(Medical Imaging)에서는 자기지도 학습을 통해 비용이 많이 드는 전문가 주석에 대한 의존도를 줄일 수 있다. 대규모 의료 스캔 데이터는 진단 레이블이 없더라도 유용한 해부학적 및 구조적 정보를 포함할 수 있다. CNN은 이러한 레이블이 없는 이미지에서 표현을 학습한 다음 장기 세그멘테이션, 병변 탐지, 질병 분류를 위해 미세 조정할 수 있다. 그러나 임상 배포에서는 학습된 표현이 임상적으로 의미 있는 패턴이 아니라 스캐너별 특성이나 영상 획득 편향을 반영할 수 있으므로 신중한 검증이 필요하다.

실제 CNN 파이프라인에 자기지도 학습을 통합하려면 체계적인 워크플로가 필요하다. 사전 학습 데이터셋은 대상 시각 도메인에 따라 선택해야 하며, 학습 목적 함수는 후속 작업에서 필요한 정보의 유형을 반영해야 한다. 사전 학습 이후에는 선형 프로빙과 미세 조정 실험을 통해 인코더를 평가해야 한다. 이후 생성된 모델은 일관된 데이터셋, 평가 지표, 연산 측정 조건을 사용하여 지도 학습 기준 모델과 비교해야 한다.

궁극적으로 자기지도 학습은 사람이 직접 주석을 작성한 학습 데이터에 대한 의존도를 줄임으로써 CNN이 시각적 지식을 습득하는 방식을 변화시킨다. 대조 학습, 군집화, 복원, 마스크 예측, 자기증류를 통해 합성곱 네트워크는 레이블이 없는 대규모 이미지 컬렉션으로부터 직접 의미 있는 특징 표현을 학습할 수 있다. 이렇게 사전 학습된 표현은 분류, 객체 탐지, 세그멘테이션, 산업 검사, 의료 영상, 로봇 인식 시스템 전반에서 효율적인 전이 학습, 데이터 활용도 향상, 확장 가능한 시각 지능을 구현하기 위한 기반을 제공한다.

## 15.05 Neural Architecture Search

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Neural Architecture Search (NAS) is an automated approach to designing neural network architectures by exploring different combinations of computational operations, network connections, layer configurations, and architectural parameters. Traditionally, CNN architectures are designed manually by researchers and engineers who determine the number of layers, kernel sizes, channel dimensions, activation functions, and connectivity patterns. Although manual design has produced highly successful architectures, it requires substantial expertise, experimentation, and computational resources. NAS aims to automate this process by systematically searching for architectures that satisfy specified performance and efficiency requirements.

The fundamental objective of NAS is to identify a neural network architecture that performs effectively on a target task while meeting practical constraints. These constraints may include classification accuracy, inference latency, memory consumption, parameter count, floating-point operations, and energy efficiency. Rather than optimizing only model accuracy, modern NAS approaches increasingly consider deployment environments and hardware characteristics. This makes architecture search particularly relevant to mobile vision, embedded systems, industrial inspection, and robotic perception.

A typical NAS framework consists of three major components: a search space, a search strategy, and an evaluation strategy. The search space defines the architectures that can be constructed. The search strategy determines how candidate architectures are generated and selected. The evaluation strategy estimates the performance of each candidate. These components interact throughout the optimization process, gradually identifying architectures that provide a suitable balance between predictive performance and computational requirements.

The search space is one of the most important design decisions in NAS. It defines the possible network structures that the search algorithm is allowed to explore. In CNN-based NAS, the search space may include convolutional operations, pooling layers, normalization methods, activation functions, skip connections, and channel configurations. A poorly designed search space can prevent the discovery of effective architectures, while an excessively large search space can make optimization computationally impractical.

NAS search spaces are commonly classified into macro-level, micro-level, and cell-based approaches. Macro-level search explores the overall network structure, including the number and arrangement of layers, stage depths, and feature dimensions. Micro-level search focuses on individual operations and their connections within a smaller computational unit. Cell-based search discovers reusable building blocks that can be repeated throughout a larger network, reducing the complexity of architecture exploration.

In macro-level search, the algorithm may determine how many convolutional stages a network should contain, how feature map resolutions change, and how channels increase throughout the architecture. This approach provides extensive flexibility but creates a large search space. It may also require substantial computational resources because each candidate architecture can have a significantly different structure and training behavior.

Micro-level search focuses on the internal design of individual network blocks. The search algorithm may select between standard convolution, depthwise separable convolution, dilated convolution, pooling, or other operations. It can also determine how these operations are connected and whether information should pass through residual or skip connections. This approach allows detailed optimization of feature extraction while keeping the overall network structure relatively stable.

Cell-based NAS reduces search complexity by discovering a small number of reusable computational cells. A normal cell typically preserves the spatial resolution of its input, while a reduction cell decreases spatial resolution and increases feature representation capacity. Once suitable cells have been discovered, they can be repeated to construct a complete CNN. This strategy was popularized by architectures such as NASNet and has influenced many subsequent neural architecture search methods.

The search space can also include numerical hyperparameters such as kernel size, expansion ratio, channel width, depth, and the number of repeated blocks. Some NAS methods treat these parameters as discrete choices, while others optimize them continuously. The definition of the search space strongly influences the final architecture because the algorithm can only discover structures represented within its predefined candidate operations and configurations.

The search strategy determines how NAS explores candidate architectures. Early approaches used random search and evolutionary algorithms, while later methods introduced reinforcement learning, gradient-based optimization, and surrogate-based optimization. Each strategy provides a different balance between exploration, exploitation, computational cost, and search stability. The most appropriate method depends on the size of the search space, the evaluation budget, and the complexity of the target task.

Random search provides a simple baseline for architecture exploration. It randomly generates candidate networks from the predefined search space and evaluates their performance. Although it does not explicitly learn which architectural decisions are promising, random search can be surprisingly competitive when compared with more complex optimization methods. It is also useful for determining whether a sophisticated search strategy provides meaningful improvements over straightforward exploration.

Evolutionary algorithms model architecture optimization as a process of selection, mutation, and recombination. A population of candidate architectures is maintained, and each candidate receives a fitness score based on its evaluated performance. Better-performing architectures are selected as parents, and new candidates are generated by modifying their operations, connections, or structural parameters. Over multiple generations, the population evolves toward architectures with higher fitness.

Mutation operations may replace one convolutional operation with another, modify kernel sizes, change channel dimensions, or alter connectivity. Crossover operations combine structural components from different parent architectures. Evolutionary NAS is flexible because it can optimize discrete architectural decisions and accommodate multiple objectives. However, its computational cost can become high when every candidate requires extensive training and evaluation.

Reinforcement learning (RL) formulates architecture generation as a sequential decision-making problem. A controller network selects architectural components or structural decisions, and the resulting candidate architecture is evaluated on a target task. The evaluation result becomes a reward that guides the controller\'s future decisions. This approach allows the search process to learn which architectural choices are associated with better predictive performance.

In early reinforcement learning-based NAS methods, recurrent controllers generated network architectures through sequences of decisions. Each decision could specify an operation, connection, or layer configuration. The controller was updated using policy gradient methods based on the reward received after evaluating the generated architecture. Although this approach demonstrated the feasibility of automated architecture design, it often required substantial computational resources because many candidate networks had to be trained independently.

Gradient-based NAS methods approach architecture optimization differently. Instead of treating every candidate architecture as an independent discrete structure, they introduce continuous parameters that represent the relative importance of different operations. These architecture parameters are optimized through gradient descent together with the network weights. This allows multiple candidate operations to be evaluated within a unified computational graph.

Differentiable Architecture Search (DARTS) is a well-known example of gradient-based NAS. It relaxes discrete architectural decisions into continuous combinations of candidate operations. During optimization, the architecture parameters determine the contribution of each operation. After search, the operation with the strongest learned importance is typically selected to construct a discrete architecture. This approach significantly reduces the need to train each candidate network independently.

Although differentiable NAS can reduce search cost, it introduces optimization challenges. Continuous relaxation may produce architectural preferences that do not remain optimal after discretization. Some operations may receive disproportionately large weights because of differences in their optimization behavior rather than their actual architectural value. Search instability, memory consumption, and sensitivity to hyperparameters must therefore be considered when applying gradient-based NAS.

One important concern in NAS is the cost of evaluating candidate architectures. Training every candidate from random initialization to convergence is generally too expensive. This problem has encouraged the development of evaluation strategies that estimate architecture quality using fewer computational resources. Common approaches include early stopping, weight sharing, low-fidelity evaluation, and surrogate performance prediction.

Early stopping evaluates candidate networks using only a limited number of training epochs. Architectures that perform poorly during early training are eliminated, while promising candidates receive additional computational resources. This strategy can reduce total search time, although early performance does not always accurately predict final performance. Some architectures converge slowly but achieve better results after longer training.

Weight sharing allows multiple candidate architectures to share parameters within a supernetwork. Instead of independently training every candidate, the search process trains a larger network containing many possible operations and connections. Individual architectures are evaluated by activating selected paths through this supernetwork. Because candidate architectures reuse shared weights, their approximate performance can be estimated without complete independent training.

One-shot NAS is closely related to weight-sharing approaches. A supernetwork is trained once, and individual candidate architectures are extracted by selecting specific operations and connections. This reduces the repeated training cost associated with conventional architecture search. However, shared weights can introduce ranking inconsistencies because the performance of an operation within the supernetwork may differ from its performance when trained independently.

Low-fidelity evaluation provides another way to reduce architecture search costs. Candidate architectures may be evaluated using smaller datasets, lower image resolutions, fewer training epochs, or reduced model widths. These approximations allow the search algorithm to compare many candidates more quickly. However, the relative ranking of architectures under low-fidelity conditions may differ from their ranking under full training conditions, so final candidates must undergo more rigorous evaluation.

Surrogate models can estimate candidate performance based on previously evaluated architectures. Instead of training every new candidate, a predictive model learns relationships between architectural properties and observed performance. The surrogate then estimates the likely quality of unexplored candidates. This approach can improve search efficiency, especially when evaluating each candidate requires substantial computational resources.

Multi-objective optimization is an important aspect of modern NAS. In practical applications, the most accurate architecture is not necessarily the most useful one. A network with excellent accuracy may require excessive memory or inference time, making it unsuitable for deployment on embedded hardware. NAS can therefore optimize multiple objectives simultaneously, including accuracy, latency, model size, energy consumption, and throughput.

The results of multi-objective NAS are often represented through a Pareto frontier. An architecture belongs to the Pareto frontier if no other candidate is strictly better in all objectives. For example, one architecture may provide higher accuracy but require more computation, while another may offer lower latency with slightly reduced accuracy. The final selection depends on the deployment requirements and the acceptable trade-offs between competing objectives.

Hardware-aware NAS extends architecture optimization by incorporating the characteristics of the target computing platform. Different hardware devices execute convolutional operations with different efficiencies. A network with fewer floating-point operations does not necessarily achieve lower inference latency because memory access, kernel launch overhead, operator implementation, and hardware parallelism also influence execution time.

For mobile and embedded applications, NAS may search for architectures optimized for CPU, GPU, Neural Processing Unit (NPU), or specialized inference accelerators. Hardware-aware search can use measured latency, memory consumption, or energy usage as part of the optimization objective. This approach helps identify architectures that perform well under actual deployment constraints rather than relying exclusively on theoretical complexity measures.

MobileNet and EfficientNet illustrate important principles related to efficient CNN architecture design, although they are not themselves defined solely by one NAS algorithm. MobileNet emphasizes depthwise separable convolution to reduce computational requirements. EfficientNet uses compound scaling to balance network depth, width, and input resolution. These design principles have influenced hardware-efficient architecture search and the development of mobile and edge CNN models.

MnasNet is an important example of hardware-aware neural architecture search. It incorporates measured mobile inference latency into the architecture optimization process rather than relying only on theoretical operation counts. This allows the search procedure to identify models that provide a favorable accuracy-latency trade-off on actual mobile hardware. The approach demonstrates that deployment-specific measurements can be essential for practical architecture optimization.

Once a suitable architecture has been discovered, the resulting network must be trained and validated independently. Search-stage performance is not necessarily representative of final performance because candidate evaluations may use shared weights, reduced training schedules, or simplified datasets. A selected architecture should therefore undergo full training with an appropriate optimization strategy, learning rate schedule, data augmentation, and regularization configuration.

Transfer learning can also be incorporated into NAS. Instead of searching for architectures that must learn entirely from random initialization, the search process can evaluate candidate structures using pretrained weights or pretrained building blocks. This may reduce training cost and improve convergence. However, the compatibility of pretrained weights with different architectural configurations must be considered carefully.

NAS is particularly relevant to computer vision because different visual tasks impose different architectural requirements. Image classification emphasizes global semantic representation, while object detection requires multiscale feature extraction and accurate localization. Semantic segmentation requires high-resolution spatial information and effective feature fusion. A search space designed for one task may not produce an optimal architecture for another.

In object detection, NAS can optimize backbone networks, feature pyramid structures, and detection heads. The search process may explore different feature extraction stages, multiscale fusion operations, and computational configurations. This can improve the balance between detection accuracy and inference efficiency. However, the evaluation process must consider the complete detection pipeline rather than measuring backbone performance in isolation.

For semantic segmentation, architecture search can focus on encoder-decoder structures, multiscale context modules, upsampling operations, and skip connections. The objective is to preserve spatial details while extracting sufficiently rich semantic representations. Efficient segmentation architectures are particularly important for real-time applications involving autonomous navigation, industrial inspection, and embedded vision systems.

NAS can also be applied to specialized industrial computer vision tasks. Manufacturing inspection systems may require high accuracy for small defects, stable performance under changing illumination, and low inference latency. A suitable search space can emphasize fine-grained feature extraction, multiscale processing, and computationally efficient convolutional blocks. The resulting architecture should be evaluated using realistic production images rather than relying exclusively on generic benchmark datasets.

In robotics and Physical AI systems, architecture search can support the design of perception networks that operate under strict computational and energy constraints. Edge devices may have limited GPU memory, thermal capacity, and power budgets. NAS can explore architectures that balance object recognition accuracy, scene understanding, temporal processing requirements, and real-time execution. Hardware-aware evaluation is especially important because theoretical model efficiency does not always translate into reliable real-time performance.

The relationship between NAS and model compression is also important. Architecture search can identify networks with efficient structural configurations, while pruning, quantization, and knowledge distillation can further reduce deployment requirements. These methods address different aspects of model efficiency. NAS searches for suitable architectural structures, pruning removes less important parameters or channels, quantization reduces numerical precision, and knowledge distillation transfers information from a larger teacher network to a smaller student network.

Reproducibility is a major requirement in NAS research and engineering. Architecture search involves many experiments, candidate configurations, random seeds, training schedules, and evaluation measurements. Without systematic experiment tracking, it can be difficult to determine why one architecture performs better than another. Recording search spaces, controller configurations, architecture parameters, hardware specifications, and validation results is essential for reliable comparisons.

Evaluation should distinguish between search efficiency and final model quality. Search efficiency can be measured through GPU hours, total training time, number of evaluated architectures, and computational resources consumed during optimization. Final model quality should be measured using task-specific metrics such as classification accuracy, mean Average Precision, mean Intersection over Union, inference latency, memory consumption, and energy usage. Both dimensions are necessary to assess the practical value of a NAS method.

Despite its advantages, NAS has several limitations. The search process can require substantial computational resources, especially when candidate architectures are evaluated through complete training. Search results may also be sensitive to the predefined search space, optimization strategy, random initialization, and evaluation procedure. Furthermore, a model optimized for one dataset or hardware platform may not generalize effectively to another environment.

Another important limitation is the possibility of optimizing the wrong objective. If NAS focuses exclusively on validation accuracy, it may produce a network that is too large or computationally expensive for practical deployment. If it focuses only on theoretical FLOPs, it may overlook memory access costs and hardware-specific execution behavior. The objective function should therefore reflect the actual operational requirements of the target system.

In practical CNN development, NAS should be viewed as a complement to engineering knowledge rather than a complete replacement for architectural design expertise. Domain-specific requirements, data characteristics, safety constraints, deployment environments, and hardware behavior must still guide the search process. Human expertise is especially valuable when defining meaningful search spaces, selecting evaluation criteria, and interpreting the resulting architectural trade-offs.

Ultimately, Neural Architecture Search transforms neural network design from a predominantly manual process into a systematic optimization problem. Through search spaces, evolutionary algorithms, reinforcement learning, differentiable optimization, weight sharing, and hardware-aware evaluation, NAS can discover CNN architectures that balance predictive performance and practical efficiency. Its continued development provides important opportunities for automated model design across image classification, object detection, segmentation, industrial inspection, mobile vision, and Physical AI systems.

신경망 아키텍처 탐색(Neural Architecture Search, NAS)은 계산 연산, 네트워크 연결, 계층 구성, 아키텍처 파라미터의 다양한 조합을 탐색하여 신경망 아키텍처를 자동으로 설계하는 접근 방식이다. 전통적으로 CNN 아키텍처는 연구자와 엔지니어가 계층의 수, 커널 크기, 채널 차원, 활성화 함수, 연결 구조 등을 직접 결정하여 설계한다. 수작업 설계는 지금까지 매우 성공적인 아키텍처를 만들어 왔지만, 상당한 전문 지식과 반복적인 실험, 컴퓨팅 자원을 요구한다. NAS는 성능과 효율성 요구사항을 충족하는 아키텍처를 체계적으로 탐색함으로써 이러한 설계 과정을 자동화하는 것을 목표로 한다.

NAS의 기본적인 목표는 대상 작업에서 효과적으로 동작하면서 실질적인 제약 조건을 충족하는 신경망 아키텍처를 찾는 것이다. 이러한 제약 조건에는 분류 정확도, 추론 지연 시간(Inference Latency), 메모리 사용량, 파라미터 수, 부동소수점 연산량(Floating-Point Operations), 에너지 효율성이 포함될 수 있다. 최신 NAS 접근 방식은 모델 정확도만 최적화하는 대신 배포 환경과 하드웨어 특성까지 점점 더 중요하게 고려한다. 이러한 특성 때문에 NAS는 모바일 비전, 임베디드 시스템, 산업 검사, 로봇 인식 분야에서 특히 중요하다.

일반적인 NAS 프레임워크는 탐색 공간(Search Space), 탐색 전략(Search Strategy), 평가 전략(Evaluation Strategy)의 세 가지 주요 구성 요소로 이루어진다. 탐색 공간은 구성 가능한 아키텍처의 범위를 정의한다. 탐색 전략은 후보 아키텍처를 어떻게 생성하고 선택할지 결정한다. 평가 전략은 각 후보의 성능을 추정한다. 이러한 구성 요소들은 최적화 과정에서 상호작용하며 예측 성능과 연산 요구사항 사이에서 적절한 균형을 제공하는 아키텍처를 점진적으로 찾아낸다.

탐색 공간은 NAS에서 가장 중요한 설계 결정 중 하나이다. 탐색 알고리즘이 탐색할 수 있도록 허용된 네트워크 구조의 범위를 정의하기 때문이다. CNN 기반 NAS에서 탐색 공간은 합성곱 연산, 풀링 계층, 정규화 방식, 활성화 함수, 스킵 연결, 채널 구성 등을 포함할 수 있다. 탐색 공간이 적절하게 설계되지 않으면 효과적인 아키텍처를 발견하지 못할 수 있으며, 반대로 탐색 공간이 지나치게 크면 최적화에 필요한 연산 비용이 현실적으로 감당하기 어려운 수준까지 증가할 수 있다.

NAS 탐색 공간은 일반적으로 매크로 수준(Macro-level), 마이크로 수준(Micro-level), 셀 기반(Cell-based) 접근 방식으로 구분된다. 매크로 수준 탐색은 계층의 수와 배열, 단계별 깊이, 특징 차원 등을 포함한 전체 네트워크 구조를 탐색한다. 마이크로 수준 탐색은 더 작은 계산 단위 내부의 개별 연산과 연결 구조에 집중한다. 셀 기반 탐색은 더 큰 네트워크 전체에 반복적으로 사용할 수 있는 재사용 가능한 기본 블록을 탐색하여 아키텍처 탐색의 복잡성을 줄인다.

매크로 수준 탐색에서 알고리즘은 네트워크가 몇 개의 합성곱 단계로 구성되어야 하는지, 특징 맵의 해상도가 어떻게 변화해야 하는지, 아키텍처 전반에서 채널 수가 어떻게 증가해야 하는지를 결정할 수 있다. 이러한 접근 방식은 높은 유연성을 제공하지만 탐색 공간이 매우 커진다. 또한 후보 아키텍처마다 구조와 학습 동작이 크게 다를 수 있으므로 상당한 컴퓨팅 자원이 필요할 수 있다.

마이크로 수준 탐색은 개별 네트워크 블록의 내부 설계에 집중한다. 탐색 알고리즘은 일반 합성곱(Standard Convolution), 깊이별 분리 합성곱(Depthwise Separable Convolution), 팽창 합성곱(Dilated Convolution), 풀링(Pooling) 또는 기타 연산 중 하나를 선택할 수 있다. 또한 이러한 연산이 어떻게 연결되는지, 정보가 잔차 연결(Residual Connection)이나 스킵 연결을 통해 전달되어야 하는지도 결정할 수 있다. 이러한 접근 방식은 전체 네트워크 구조를 비교적 안정적으로 유지하면서 특징 추출을 세부적으로 최적화할 수 있도록 한다.

셀 기반 NAS는 재사용 가능한 소수의 계산 셀을 탐색하여 검색 복잡성을 줄인다. 일반 셀(Normal Cell)은 일반적으로 입력의 공간 해상도를 유지하고, 축소 셀(Reduction Cell)은 공간 해상도를 낮추면서 특징 표현 용량을 증가시킨다. 적합한 셀이 발견되면 이를 반복하여 전체 CNN을 구성할 수 있다. 이러한 전략은 NASNet과 같은 아키텍처를 통해 널리 알려졌으며, 이후 여러 신경망 아키텍처 탐색 방법에 영향을 미쳤다.

탐색 공간에는 커널 크기, 확장 비율(Expansion Ratio), 채널 너비(Channel Width), 네트워크 깊이, 반복 블록의 개수와 같은 수치적 하이퍼파라미터(Hyperparameter)도 포함될 수 있다. 일부 NAS 방법은 이러한 파라미터를 이산적인 선택지로 취급하는 반면, 다른 방법은 연속적인 값으로 최적화한다. 탐색 공간의 정의는 최종 아키텍처에 강한 영향을 미친다. 알고리즘은 사전에 정의된 후보 연산과 구성 안에서만 구조를 발견할 수 있기 때문이다.

탐색 전략은 NAS가 후보 아키텍처를 어떻게 탐색할지 결정한다. 초기 접근 방식은 무작위 탐색(Random Search)과 진화 알고리즘(Evolutionary Algorithm)을 사용했으며, 이후 강화 학습(Reinforcement Learning), 기울기 기반 최적화(Gradient-based Optimization), 대리 모델 기반 최적화(Surrogate-based Optimization)가 도입되었다. 각 전략은 탐색, 활용, 연산 비용, 탐색 안정성 사이에서 서로 다른 균형을 제공한다. 가장 적절한 방법은 탐색 공간의 크기, 평가 예산, 대상 작업의 복잡성에 따라 달라진다.

무작위 탐색은 아키텍처 탐색을 위한 간단한 기준 방법을 제공한다. 사전에 정의된 탐색 공간에서 후보 네트워크를 무작위로 생성하고 성능을 평가한다. 어떤 아키텍처 결정이 유망한지 명시적으로 학습하지는 않지만, 무작위 탐색은 더 복잡한 최적화 방법과 비교해도 놀라울 정도로 경쟁력 있는 결과를 제공할 수 있다. 또한 정교한 탐색 전략이 단순한 탐색 방식보다 실질적인 성능 개선을 제공하는지 판단하기 위한 기준으로도 유용하다.

진화 알고리즘은 아키텍처 최적화를 선택, 변이, 재조합의 과정으로 모델링한다. 후보 아키텍처 집단을 유지하고 각 후보의 평가 성능을 기반으로 적합도 점수(Fitness Score)를 부여한다. 성능이 우수한 아키텍처를 부모로 선택하고 연산, 연결 또는 구조적 파라미터를 변경하여 새로운 후보를 생성한다. 여러 세대에 걸쳐 이러한 과정을 반복하면 집단은 더 높은 적합도를 가진 아키텍처 방향으로 진화한다.

변이 연산(Mutation Operation)은 하나의 합성곱 연산을 다른 연산으로 교체하거나 커널 크기를 변경하고, 채널 차원을 수정하거나 연결 구조를 변경할 수 있다. 교차 연산(Crossover Operation)은 서로 다른 부모 아키텍처의 구조적 구성 요소를 결합한다. 진화 기반 NAS는 이산적인 아키텍처 결정을 최적화하고 여러 목적 함수를 수용할 수 있다는 점에서 유연하다. 그러나 모든 후보를 충분히 학습하고 평가해야 한다면 연산 비용이 상당히 높아질 수 있다.

강화 학습(Reinforcement Learning, RL)은 아키텍처 생성을 순차적인 의사결정 문제로 구성한다. 컨트롤러 네트워크(Controller Network)는 아키텍처 구성 요소나 구조적 결정을 선택하고, 생성된 후보 아키텍처는 대상 작업을 통해 평가된다. 평가 결과는 보상(Reward)이 되어 컨트롤러의 이후 의사결정을 유도한다. 이러한 접근 방식은 어떤 아키텍처 선택이 더 나은 예측 성능과 관련되는지 탐색 과정에서 학습할 수 있도록 한다.

초기 강화 학습 기반 NAS 방법에서는 순환 컨트롤러(Recurrent Controller)가 일련의 의사결정을 통해 네트워크 아키텍처를 생성했다. 각 의사결정은 연산, 연결 또는 계층 구성을 지정할 수 있었다. 컨트롤러는 생성된 아키텍처를 평가한 후 받은 보상을 기반으로 정책 기울기(Policy Gradient) 방법을 사용하여 갱신되었다. 이러한 접근 방식은 자동화된 아키텍처 설계의 가능성을 보여주었지만, 많은 후보 네트워크를 독립적으로 학습해야 했기 때문에 상당한 컴퓨팅 자원을 요구하는 경우가 많았다.

기울기 기반 NAS(Gradient-based NAS)는 아키텍처 최적화에 다른 방식으로 접근한다. 각각의 후보 아키텍처를 독립적인 이산 구조로 취급하는 대신, 서로 다른 연산의 상대적 중요도를 나타내는 연속적인 파라미터를 도입한다. 이러한 아키텍처 파라미터는 네트워크 가중치와 함께 경사 하강법(Gradient Descent)을 통해 최적화된다. 이를 통해 하나의 통합된 계산 그래프 내에서 여러 후보 연산을 평가할 수 있다.

미분 가능한 아키텍처 탐색(Differentiable Architecture Search, DARTS)은 기울기 기반 NAS의 대표적인 사례이다. DARTS는 이산적인 아키텍처 결정을 후보 연산의 연속적인 조합으로 완화한다. 최적화 과정에서 아키텍처 파라미터는 각 연산의 기여도를 결정한다. 탐색이 끝나면 일반적으로 학습된 중요도가 가장 높은 연산을 선택하여 이산적인 아키텍처를 구성한다. 이러한 접근 방식은 각 후보 네트워크를 독립적으로 학습해야 하는 필요성을 크게 줄인다.

미분 가능한 NAS는 탐색 비용을 줄일 수 있지만, 최적화 과정에서 새로운 문제를 발생시킨다. 연속적인 완화 과정에서 최적이라고 판단된 아키텍처가 이산화 이후에도 최적의 성능을 유지하지 못할 수 있다. 일부 연산은 실제 아키텍처적 가치 때문이 아니라 최적화 과정의 특성 차이로 인해 지나치게 높은 가중치를 받을 수 있다. 따라서 기울기 기반 NAS를 적용할 때는 탐색 불안정성, 메모리 사용량, 하이퍼파라미터 민감성을 고려해야 한다.

NAS에서 중요한 문제 중 하나는 후보 아키텍처를 평가하는 데 필요한 비용이다. 모든 후보를 무작위 초기화부터 수렴할 때까지 학습하는 것은 일반적으로 지나치게 많은 비용을 요구한다. 이러한 문제로 인해 더 적은 컴퓨팅 자원을 사용하여 아키텍처의 품질을 추정하는 평가 전략이 개발되었다. 일반적인 접근 방식에는 조기 종료(Early Stopping), 가중치 공유(Weight Sharing), 저충실도 평가(Low-fidelity Evaluation), 대리 성능 예측(Surrogate Performance Prediction)이 포함된다.

조기 종료는 제한된 학습 에포크(Epoch)만 사용하여 후보 네트워크를 평가한다. 초기 학습에서 성능이 낮은 아키텍처는 제거하고 유망한 후보에는 추가적인 컴퓨팅 자원을 할당한다. 이러한 전략은 전체 탐색 시간을 줄일 수 있지만, 초기 성능이 항상 최종 성능을 정확하게 예측하는 것은 아니다. 일부 아키텍처는 수렴 속도가 느리지만 충분히 오랜 시간 학습하면 더 좋은 결과를 달성할 수 있다.

가중치 공유는 여러 후보 아키텍처가 슈퍼네트워크(Supernetwork) 내부의 파라미터를 공유하도록 한다. 모든 후보를 독립적으로 학습하는 대신, 탐색 과정에서 다양한 연산과 연결을 포함하는 더 큰 네트워크를 학습한다. 개별 아키텍처는 이 슈퍼네트워크에서 특정 경로를 활성화하여 평가한다. 후보 아키텍처가 공유 가중치를 재사용하기 때문에 완전한 독립 학습 없이도 근사적인 성능을 추정할 수 있다.

원샷 NAS(One-shot NAS)는 가중치 공유 접근 방식과 밀접하게 관련되어 있다. 슈퍼네트워크를 한 번 학습한 후 특정 연산과 연결을 선택하여 개별 후보 아키텍처를 추출한다. 이를 통해 기존 아키텍처 탐색에서 발생하는 반복적인 학습 비용을 줄일 수 있다. 그러나 슈퍼네트워크 내부에서 연산이 보여주는 성능과 독립적으로 학습했을 때의 성능이 다를 수 있기 때문에 공유 가중치로 인해 후보 간 순위가 일치하지 않는 문제가 발생할 수 있다.

저충실도 평가(Low-fidelity Evaluation)는 아키텍처 탐색 비용을 줄이는 또 다른 방법이다. 후보 아키텍처를 더 작은 데이터셋, 낮은 이미지 해상도, 적은 학습 에포크 또는 감소된 모델 너비를 사용하여 평가할 수 있다. 이러한 근사적인 평가를 통해 탐색 알고리즘은 더 많은 후보를 빠르게 비교할 수 있다. 그러나 저충실도 환경에서의 아키텍처 순위는 전체 학습 환경에서의 순위와 다를 수 있으므로 최종 후보는 더 엄격한 평가를 거쳐야 한다.

대리 모델(Surrogate Model)은 이전에 평가된 아키텍처를 기반으로 후보의 성능을 추정할 수 있다. 새로운 후보를 매번 학습하는 대신, 예측 모델이 아키텍처의 속성과 관측된 성능 사이의 관계를 학습한다. 이후 대리 모델은 아직 탐색하지 않은 후보의 예상 품질을 추정한다. 각 후보를 평가하는 데 상당한 연산 자원이 필요한 경우 이러한 접근 방식은 탐색 효율성을 개선할 수 있다.

다중 목적 최적화(Multi-objective Optimization)는 현대 NAS의 중요한 요소이다. 실제 애플리케이션에서는 정확도가 가장 높은 아키텍처가 반드시 가장 유용한 것은 아니다. 정확도가 우수한 네트워크라도 지나치게 많은 메모리나 추론 시간을 요구하면 임베디드 하드웨어에 배포하기 어려울 수 있다. 따라서 NAS는 정확도, 지연 시간, 모델 크기, 에너지 소비, 처리량을 포함한 여러 목적을 동시에 최적화할 수 있다.

다중 목적 NAS의 결과는 일반적으로 파레토 프런티어(Pareto Frontier)로 표현된다. 어떤 아키텍처가 모든 목적에서 다른 후보보다 엄격하게 우수하지 않다면 해당 아키텍처는 파레토 프런티어에 속한다. 예를 들어 하나의 아키텍처는 더 높은 정확도를 제공하지만 더 많은 연산을 요구할 수 있고, 다른 아키텍처는 정확도가 약간 낮은 대신 더 짧은 지연 시간을 제공할 수 있다. 최종 선택은 배포 요구사항과 서로 경쟁하는 목표 사이에서 허용 가능한 절충 관계에 따라 결정된다.

하드웨어 인식 NAS(Hardware-aware NAS)는 대상 컴퓨팅 플랫폼의 특성을 아키텍처 최적화에 반영한다. 서로 다른 하드웨어 장치는 합성곱 연산을 서로 다른 효율성으로 실행한다. 부동소수점 연산량이 적은 네트워크가 반드시 더 낮은 추론 지연 시간을 달성하는 것은 아니다. 메모리 접근, 커널 실행 오버헤드(Kernel Launch Overhead), 연산자 구현, 하드웨어 병렬 처리 능력도 실제 실행 성능에 영향을 미치기 때문이다.

모바일 및 임베디드 애플리케이션에서 NAS는 CPU, GPU, 신경망 처리 장치(Neural Processing Unit, NPU) 또는 특수 추론 가속기에 최적화된 아키텍처를 탐색할 수 있다. 하드웨어 인식 탐색은 측정된 지연 시간, 메모리 소비량, 에너지 사용량을 최적화 목적 함수의 일부로 활용할 수 있다. 이러한 접근 방식은 이론적인 복잡도 지표에만 의존하지 않고 실제 배포 제약 조건에서 우수하게 동작하는 아키텍처를 찾는 데 도움을 준다.

MobileNet과 EfficientNet은 효율적인 CNN 아키텍처 설계와 관련된 중요한 원리를 보여준다. 다만 이들 자체가 하나의 NAS 알고리즘만으로 정의되는 것은 아니다. MobileNet은 연산 요구량을 줄이기 위해 깊이별 분리 합성곱(Depthwise Separable Convolution)을 강조한다. EfficientNet은 네트워크 깊이, 너비, 입력 해상도의 균형을 맞추기 위해 복합 스케일링(Compound Scaling)을 사용한다. 이러한 설계 원리는 하드웨어 효율적인 아키텍처 탐색과 모바일 및 엣지 CNN 모델 개발에 영향을 미쳤다.

MnasNet은 하드웨어 인식 신경망 아키텍처 탐색의 중요한 사례이다. 이 방식은 이론적인 연산량에만 의존하지 않고 실제 모바일 추론 지연 시간을 아키텍처 최적화 과정에 반영한다. 이를 통해 탐색 절차는 실제 모바일 하드웨어에서 정확도와 지연 시간 사이의 유리한 균형을 제공하는 모델을 찾을 수 있다. 이 접근 방식은 실제 아키텍처 최적화에서 배포 환경에 특화된 측정값이 필수적일 수 있음을 보여준다.

적합한 아키텍처가 발견되면 생성된 네트워크는 독립적으로 학습하고 검증해야 한다. 탐색 단계의 성능은 최종 성능을 반드시 대표하지는 않는다. 후보 평가 과정에서 공유 가중치, 축소된 학습 일정, 단순화된 데이터셋을 사용할 수 있기 때문이다. 따라서 선택된 아키텍처는 적절한 최적화 전략, 학습률 스케줄, 데이터 증강, 정규화 설정을 적용하여 전체 학습 과정을 거쳐야 한다.

전이 학습(Transfer Learning)도 NAS에 통합할 수 있다. 완전히 무작위 초기화된 상태에서 학습해야 하는 아키텍처를 탐색하는 대신, 사전 학습된 가중치나 사전 학습된 기본 블록을 사용하여 후보 구조를 평가할 수 있다. 이를 통해 학습 비용을 줄이고 수렴을 개선할 수 있다. 그러나 서로 다른 아키텍처 구성에서 사전 학습된 가중치를 호환하여 사용할 수 있는지 신중하게 고려해야 한다.

NAS는 시각적 작업마다 서로 다른 아키텍처 요구사항이 존재하기 때문에 컴퓨터 비전 분야에서 특히 중요하다. 이미지 분류는 전역적인 의미 표현(Global Semantic Representation)을 강조하는 반면, 객체 탐지는 다중 스케일 특징 추출과 정확한 위치 추정을 요구한다. 시맨틱 세그멘테이션은 고해상도 공간 정보와 효과적인 특징 융합(Feature Fusion)을 필요로 한다. 하나의 작업을 위해 설계된 탐색 공간이 다른 작업에서도 최적의 아키텍처를 생성하는 것은 아니다.

객체 탐지(Object Detection)에서는 NAS를 통해 백본 네트워크(Backbone Network), 특징 피라미드 구조(Feature Pyramid Structure), 탐지 헤드(Detection Head)를 최적화할 수 있다. 탐색 과정에서는 서로 다른 특징 추출 단계, 다중 스케일 융합 연산, 연산 구성을 탐색할 수 있다. 이를 통해 탐지 정확도와 추론 효율성 사이의 균형을 개선할 수 있다. 그러나 평가 과정에서는 백본의 성능만 개별적으로 측정하는 대신 전체 객체 탐지 파이프라인을 고려해야 한다.

시맨틱 세그멘테이션(Semantic Segmentation)에서는 인코더-디코더 구조, 다중 스케일 문맥 모듈(Multiscale Context Module), 업샘플링 연산, 스킵 연결에 초점을 맞추어 아키텍처 탐색을 수행할 수 있다. 목표는 충분히 풍부한 의미적 표현을 추출하면서 공간적 세부 정보를 보존하는 것이다. 효율적인 세그멘테이션 아키텍처는 자율 주행, 산업 검사, 임베디드 비전 시스템과 관련된 실시간 애플리케이션에서 특히 중요하다.

NAS는 특수한 산업용 컴퓨터 비전 작업에도 적용할 수 있다. 제조 검사 시스템은 작은 결함에 대한 높은 정확도, 변화하는 조명 환경에서의 안정적인 성능, 낮은 추론 지연 시간을 요구할 수 있다. 적절한 탐색 공간은 세밀한 특징 추출, 다중 스케일 처리, 연산 효율적인 합성곱 블록을 강조하도록 설계할 수 있다. 최종 아키텍처는 일반적인 벤치마크 데이터셋에만 의존하지 않고 실제 생산 환경에서 수집된 이미지로 평가해야 한다.

로보틱스와 피지컬 AI(Physical AI) 시스템에서 아키텍처 탐색은 엄격한 연산 및 에너지 제약 조건에서 작동하는 인식 네트워크 설계를 지원할 수 있다. 엣지 장치는 GPU 메모리, 열용량, 전력 예산이 제한적일 수 있다. NAS는 객체 인식 정확도, 장면 이해, 시간적 처리 요구사항, 실시간 실행 성능 사이에서 균형을 이루는 아키텍처를 탐색할 수 있다. 이론적인 모델 효율성이 항상 안정적인 실시간 성능으로 이어지는 것은 아니므로 하드웨어 인식 평가는 특히 중요하다.

NAS와 모델 압축(Model Compression)의 관계도 중요하다. 아키텍처 탐색은 효율적인 구조를 가진 네트워크를 발견할 수 있으며, 가지치기(Pruning), 양자화(Quantization), 지식 증류(Knowledge Distillation)를 추가로 적용하여 배포 요구사항을 더욱 줄일 수 있다. 이러한 방법은 모델 효율성의 서로 다른 측면을 해결한다. NAS는 적합한 아키텍처 구조를 탐색하고, 가지치기는 중요도가 낮은 파라미터나 채널을 제거하며, 양자화는 수치 정밀도를 낮추고, 지식 증류는 대형 교사 네트워크(Teacher Network)의 정보를 더 작은 학생 네트워크(Student Network)로 전달한다.

재현성(Reproducibility)은 NAS 연구와 엔지니어링에서 중요한 요구사항이다. 아키텍처 탐색에는 수많은 실험, 후보 구성, 무작위 시드(Random Seed), 학습 일정, 평가 측정값이 포함된다. 체계적인 실험 추적(Experiment Tracking)이 없다면 특정 아키텍처가 다른 아키텍처보다 우수한 성능을 보이는 이유를 파악하기 어려울 수 있다. 신뢰할 수 있는 비교를 위해서는 탐색 공간, 컨트롤러 구성, 아키텍처 파라미터, 하드웨어 사양, 검증 결과를 기록하는 것이 필수적이다.

평가에서는 탐색 효율성과 최종 모델 품질을 구분해야 한다. 탐색 효율성은 GPU 사용 시간, 전체 학습 시간, 평가된 아키텍처의 수, 최적화 과정에서 소비된 컴퓨팅 자원을 통해 측정할 수 있다. 최종 모델 품질은 분류 정확도, 평균 정밀도 평균(Mean Average Precision, mAP), 평균 교집합 대비 합집합(Mean Intersection over Union, mIoU), 추론 지연 시간, 메모리 소비량, 에너지 사용량과 같은 작업별 지표로 측정해야 한다. NAS 방법의 실질적인 가치를 평가하려면 두 가지 측면이 모두 필요하다.

NAS에는 여러 장점이 있지만 몇 가지 한계도 존재한다. 특히 후보 아키텍처를 완전히 학습하여 평가하는 경우 탐색 과정에서 상당한 컴퓨팅 자원이 필요할 수 있다. 탐색 결과는 사전에 정의된 탐색 공간, 최적화 전략, 무작위 초기화, 평가 절차에 민감할 수 있다. 또한 특정 데이터셋이나 하드웨어 플랫폼에 최적화된 모델이 다른 환경에서도 효과적으로 일반화된다는 보장은 없다.

또 다른 중요한 한계는 잘못된 목적 함수를 최적화할 가능성이다. NAS가 검증 정확도에만 집중하면 실제 배포에 지나치게 크거나 연산 비용이 높은 네트워크를 생성할 수 있다. 이론적인 FLOPs에만 집중하면 메모리 접근 비용과 하드웨어별 실행 특성을 간과할 수 있다. 따라서 목적 함수는 대상 시스템의 실제 운영 요구사항을 반영하도록 설계해야 한다.

실제 CNN 개발에서 NAS는 아키텍처 설계 전문성을 완전히 대체하는 기술이 아니라 엔지니어링 지식을 보완하는 기술로 이해해야 한다. 도메인별 요구사항, 데이터 특성, 안전 제약 조건, 배포 환경, 하드웨어 동작 특성이 여전히 탐색 과정을 이끌어야 한다. 의미 있는 탐색 공간을 정의하고, 평가 기준을 선택하며, 탐색 결과에서 나타나는 아키텍처 간 절충 관계를 해석하는 과정에서 인간의 전문성은 특히 중요하다.

궁극적으로 신경망 아키텍처 탐색(Neural Architecture Search, NAS)은 신경망 설계를 주로 수작업으로 수행하던 과정에서 체계적인 최적화 문제로 전환한다. 탐색 공간, 진화 알고리즘, 강화 학습, 미분 가능한 최적화, 가중치 공유, 하드웨어 인식 평가를 통해 NAS는 예측 성능과 실질적인 효율성 사이에서 균형을 이루는 CNN 아키텍처를 발견할 수 있다. NAS의 지속적인 발전은 이미지 분류, 객체 탐지, 세그멘테이션, 산업 검사, 모바일 비전, 피지컬 AI 시스템 전반에서 자동화된 모델 설계를 위한 중요한 기회를 제공한다.

## 15.06 CNNs Beyond Images

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Convolutional Neural Networks (CNNs) were originally developed to process grid-structured visual data, particularly two-dimensional images. Their ability to extract local patterns through shared convolutional filters made them highly effective for image classification, object detection, and semantic segmentation. However, the underlying principles of convolution are not limited to conventional images. CNNs can process many other forms of structured data, including audio signals, time-series measurements, medical volumes, three-dimensional point representations, scientific measurements, and spatial sensor data. Extending CNNs beyond images requires adapting convolution operations to the structural characteristics of each data domain.

The fundamental advantage of convolution is its ability to identify local relationships through shared parameters. A convolutional filter examines a local region of the input and produces a feature response based on the patterns detected within that region. The same filter is applied across different positions, allowing the network to recognize similar patterns regardless of their absolute location. This property, known as translation equivariance, is useful whenever meaningful information is distributed across an ordered or spatially structured input.

When CNNs are applied beyond conventional images, the meaning of the convolution dimensions changes according to the input representation. In an image, the dimensions represent height and width. In an audio signal, a one-dimensional convolution operates along time. In a volumetric medical scan, three-dimensional convolution operates across spatial depth, height, and width. In multidimensional scientific data, convolution may operate across several physical or measurement dimensions. The mathematical operation remains similar, but the interpretation of local neighborhoods changes.

One-dimensional Convolutional Neural Networks (1D CNNs) are particularly important for processing sequential signals. Unlike two-dimensional CNNs, which operate across image height and width, 1D CNNs apply convolutional filters along a single ordered dimension. This dimension may represent time, frequency, sensor measurements, or another sequential variable. Each filter identifies local patterns within a sequence, making 1D CNNs suitable for applications where neighboring observations contain meaningful relationships.

A typical 1D CNN consists of convolutional layers, nonlinear activation functions, normalization layers, and optional pooling operations. The convolutional layers extract local patterns, while nonlinear activations allow the network to model complex relationships. Pooling or strided convolution reduces the sequence length and increases the effective receptive field. Multiple layers progressively transform low-level signal patterns into higher-level representations that can support classification, regression, or anomaly detection.

In audio processing, CNNs can operate directly on raw waveforms or on transformed representations such as spectrograms. Raw audio is a one-dimensional time-series signal whose amplitude changes continuously over time. A 1D CNN can learn local waveform patterns, transient events, and temporal structures directly from the signal. However, learning useful frequency-related features from raw waveforms may require carefully designed architectures and sufficient training data.

Spectrogram-based CNNs provide another effective approach to audio understanding. A spectrogram represents the distribution of signal energy across time and frequency. It is commonly generated using the Short-Time Fourier Transform (STFT), which divides a signal into overlapping windows and computes its frequency components. The resulting representation can be treated as a two-dimensional input, allowing conventional 2D CNN architectures to extract local time-frequency patterns.

Mel spectrograms are frequently used in speech and audio classification because they represent frequency information on a perceptually motivated scale. The Mel scale provides greater resolution in frequency regions where human hearing is more sensitive. CNNs trained on Mel spectrograms can learn patterns associated with speech phonemes, environmental sounds, music characteristics, and acoustic events. This approach is widely used in speech recognition components, sound classification, and audio event detection.

In speech processing, CNNs can identify local acoustic patterns that correspond to phonetic structures. However, speech contains long-range temporal dependencies, and the meaning of an utterance depends on the order of sounds and words. Therefore, CNNs are often combined with recurrent networks, temporal convolutional networks, or attention-based architectures. These combinations allow local acoustic feature extraction to be integrated with broader temporal and linguistic context.

Temporal Convolutional Networks (TCNs) extend one-dimensional convolution to model longer sequential dependencies. They commonly use causal convolutions, dilated convolutions, and residual connections. Causal convolution ensures that the prediction at a given time step depends only on current and previous observations. This is essential for online prediction because future information is unavailable during real-time processing.

Dilated convolution expands the receptive field without requiring a proportional increase in the number of parameters. By introducing gaps between kernel elements, a convolutional filter can access observations separated by larger temporal intervals. Multiple layers with increasing dilation rates can capture both short-term and long-term patterns. This approach is useful in audio generation, sensor forecasting, industrial monitoring, and other sequential applications.

CNNs are also widely applicable to time-series analysis. Time-series data consists of observations collected sequentially, often at regular intervals. Examples include temperature measurements, vibration signals, financial indicators, energy consumption, equipment telemetry, and physiological measurements. CNNs can identify local trends, periodic structures, sudden changes, and characteristic signal patterns that are useful for classification and forecasting.

In industrial systems, time-series CNNs can process vibration and current measurements from rotating machinery. Changes in vibration patterns may indicate bearing wear, imbalance, misalignment, or mechanical damage. A 1D CNN can learn discriminative signal features from historical operating data and classify machine conditions. When trained on sufficiently representative data, these models can support predictive maintenance and early fault detection.

Multichannel time-series data introduces an additional dimension representing different sensors or measurement variables. For example, an industrial machine may provide temperature, pressure, vibration, current, and rotational speed measurements simultaneously. A CNN can process these channels jointly to identify relationships between measurements. The channel dimension represents different input variables rather than spatial color channels, so preprocessing and channel interpretation must reflect the physical meaning of each sensor.

Time-series classification and forecasting require different output structures. Classification models predict a category representing the overall sequence or a particular time interval. Forecasting models estimate future values based on historical observations. CNN-based forecasting architectures use convolutional filters to extract temporal patterns and transform them into future predictions. Dilated and causal convolutions are particularly useful when the model must preserve temporal ordering and operate without access to future observations.

CNNs can also process structured data generated by medical and scientific instruments. Electrocardiogram (ECG) signals, electroencephalogram (EEG) recordings, and electromyography (EMG) measurements are examples of physiological time-series data. One-dimensional CNNs can learn waveform characteristics associated with cardiac rhythms, brain activity patterns, and muscle activation. These representations can support signal classification, event detection, and clinical decision-support research.

In medical imaging, CNNs extend beyond conventional two-dimensional photographs to volumetric and multidimensional representations. Computed Tomography (CT) and Magnetic Resonance Imaging (MRI) generate sequences of spatially related slices that represent internal anatomical structures. Three-dimensional CNNs can process these volumes jointly, preserving relationships across neighboring slices. This is important for understanding anatomical continuity, tumor morphology, and the spatial extent of pathological regions.

Medical imaging can also involve multiple modalities or imaging sequences. For example, MRI examinations may contain T1-weighted, T2-weighted, and other contrast representations. CNN architectures can process these modalities through separate branches or combine them as multiple input channels. Multimodal feature fusion allows the model to exploit complementary anatomical and pathological information. However, differences in resolution, alignment, and acquisition protocols must be addressed during preprocessing.

Beyond regular grids, CNN principles can be adapted to point clouds and three-dimensional geometric data. Point clouds represent objects or environments as collections of spatial coordinates, sometimes accompanied by color, intensity, or other attributes. Unlike images, point clouds do not have a naturally ordered grid structure. Their points may be sampled irregularly, and the same object can be represented by different point distributions. Consequently, conventional convolution cannot be applied directly without an appropriate neighborhood representation.

Point cloud networks address this challenge by constructing local neighborhoods around individual points. The network aggregates information from nearby points using geometric relationships, learned weights, or local feature transformations. Some architectures use voxelization to convert point clouds into regular three-dimensional grids, enabling conventional 3D convolution. Other approaches operate directly on point neighborhoods and use specialized operators to preserve geometric information.

Voxel-based CNNs convert three-dimensional space into a regular grid of volumetric cells. Each voxel stores information about the presence of points or associated geometric features. A 3D CNN can then extract spatial patterns from this representation. Although voxelization simplifies the application of convolution, it may introduce quantization errors and require substantial memory at high spatial resolutions. Sparse convolution techniques address this limitation by processing only occupied or relevant spatial regions.

Sparse convolution is especially important in three-dimensional perception systems such as autonomous driving and robotics. LiDAR sensors generate point clouds that are typically sparse and unevenly distributed across space. Processing the entire three-dimensional volume using dense convolution can waste substantial computational resources. Sparse convolution architectures reduce unnecessary operations by concentrating computation on occupied voxels and their relevant neighborhoods.

CNNs can also be applied to graph-structured data, although graph neural networks are often more suitable when the input has irregular relationships. A graph consists of nodes and edges, where nodes represent entities and edges represent relationships between them. Conventional convolution assumes a regular neighborhood structure, while graphs may contain different numbers of neighbors for each node. Graph convolutional networks extend feature aggregation to these irregular structures by combining information from connected nodes.

The relationship between CNNs and graph neural networks is important because both architectures rely on local information aggregation and shared transformation functions. In a regular image grid, neighboring pixels have predictable spatial relationships, making standard convolution efficient. In a graph, the neighborhood structure must be explicitly represented or learned. Graph-based approaches can therefore be considered an extension of local feature processing to irregular relational domains.

Scientific computing provides additional opportunities for convolutional architectures. Physical simulations and environmental models generate structured fields representing temperature, pressure, velocity, density, and other physical quantities. CNNs can learn relationships between neighboring locations and approximate complex transformations of these fields. They can also be used to accelerate parts of numerical simulation pipelines or predict the evolution of spatially distributed physical systems.

For example, fluid dynamics simulations generate velocity and pressure fields across spatial grids. CNN-based models can learn mappings between physical states and approximate the evolution of fluid behavior. Such models may provide faster predictions than traditional numerical solvers for specific applications. However, physical consistency, boundary conditions, conservation laws, and generalization across different simulation settings must be considered carefully.

Remote sensing and geospatial analysis also use CNNs beyond conventional photographs. Satellite and aerial sensors collect multispectral and hyperspectral data containing information across multiple wavelength bands. These inputs can contain dozens or hundreds of channels rather than the three channels commonly found in RGB images. CNNs can learn spectral and spatial patterns associated with vegetation, water bodies, soil conditions, urban structures, and environmental changes.

Multispectral CNNs can combine spatial feature extraction with spectral information processing. A conventional 2D convolution treats different spectral bands as input channels, while more specialized architectures may use three-dimensional or spectral-spatial convolutions. These models can distinguish materials and surface conditions that appear visually similar in ordinary RGB images. Their effectiveness depends on sensor calibration, atmospheric correction, spatial resolution, and the quality of ground-truth data.

Hyperspectral imaging introduces additional challenges because adjacent wavelength bands are highly correlated. Processing all bands independently may increase computational cost and introduce redundant information. CNN architectures can use spectral dimensionality reduction, grouped convolution, or three-dimensional spectral-spatial operations to capture meaningful relationships efficiently. These techniques are valuable in agriculture, mineral exploration, environmental monitoring, and industrial material inspection.

CNNs can also process data from event-based cameras. Unlike conventional cameras that capture complete images at fixed time intervals, event cameras report changes in brightness at individual pixel locations. Their output is a stream of asynchronous events containing spatial coordinates, timestamps, and polarity information. Event data can be converted into structured representations such as event frames, voxel grids, or time surfaces before being processed by CNNs.

Event-based CNN processing is particularly useful for high-speed motion analysis and challenging lighting conditions. Because event cameras respond to changes rather than continuously recording full frames, they can provide high temporal resolution and reduced redundant information. CNNs operating on event representations can support motion estimation, object tracking, gesture recognition, and robotic perception. However, event representation design and synchronization with other sensors remain important engineering challenges.

In robotics, CNNs can process multiple types of sensor data to support environmental perception and decision-making. RGB cameras provide appearance information, depth sensors provide geometric measurements, LiDAR provides spatial range observations, and inertial measurement units provide motion-related information. Each sensor produces data with different structures and sampling characteristics. CNN-based feature extraction can be adapted to these representations before the resulting features are combined through multimodal fusion architectures.

Sensor fusion is particularly important in Physical AI systems because reliable perception requires more than visual appearance alone. A robot operating in an industrial environment may need to recognize an object, estimate its distance, determine its movement, and understand its relationship with surrounding equipment. CNNs can extract features from individual sensor modalities, while fusion modules combine complementary information into a shared representation. Temporal processing can then track how the environment changes over time.

The integration of CNNs with multimodal architectures extends their application beyond individual data types. A model may combine camera images, audio signals, time-series measurements, depth maps, and textual descriptions. Each modality can use a specialized encoder, including 1D CNNs for audio or time-series signals, 2D CNNs for images, and 3D CNNs for volumetric data. The resulting feature representations can be aligned and integrated through attention, concatenation, or learned fusion mechanisms.

Training CNNs beyond images requires careful consideration of data representation and preprocessing. Sequential signals may require normalization, filtering, resampling, and window segmentation. Volumetric data may require spatial resampling and voxel normalization. Point clouds may require coordinate normalization and neighborhood construction. Multispectral data may require band calibration and dimensionality reduction. The preprocessing pipeline must preserve the physical meaning and structural relationships of the original measurements.

The choice of convolution dimensionality should reflect the structure of the input data. One-dimensional convolution is appropriate for ordered sequences, two-dimensional convolution is suitable for regular spatial grids, and three-dimensional convolution is useful for volumetric or spatiotemporal data. Specialized architectures may be required when the input is irregular, sparse, graph-structured, or asynchronous. Selecting the correct representation is often more important than simply increasing network depth or parameter count.

Evaluation must also be adapted to the target data domain. Audio classification may use accuracy, precision, recall, F1-score, and event-based detection metrics. Time-series forecasting may use Mean Absolute Error, Root Mean Squared Error, and task-specific prediction measures. Medical segmentation may use Dice similarity and volumetric Intersection over Union. Point cloud classification and segmentation require geometric and point-level evaluation metrics. These measures should reflect both predictive quality and practical operational requirements.

Deployment considerations become especially important when CNNs process high-frequency sensor streams or multidimensional data. Large temporal windows and volumetric tensors can increase memory consumption and inference latency. Efficient convolutional operations, reduced feature dimensions, quantization, pruning, and hardware-specific optimization can improve execution efficiency. Real-time systems must also consider sensor synchronization, data buffering, preprocessing latency, and the time required to produce actionable predictions.

Ultimately, CNNs should be understood not simply as image-processing networks but as general-purpose architectures for learning local patterns from structured data. By adapting convolutional operations to temporal, spectral, volumetric, geometric, and relational representations, CNN-based systems can process a wide range of information beyond conventional images. These capabilities provide an important foundation for audio intelligence, time-series analysis, medical imaging, scientific computing, remote sensing, industrial monitoring, and Physical AI systems that integrate multiple sensor modalities into intelligent perception and decision-making.

합성곱 신경망(Convolutional Neural Network, CNN)은 원래 2차원 이미지와 같이 격자 형태로 구조화된 시각 데이터를 처리하기 위해 개발되었다. 공유 합성곱 필터(Shared Convolutional Filter)를 통해 국소적인 패턴을 추출하는 능력은 CNN을 이미지 분류, 객체 탐지, 시맨틱 세그멘테이션 분야에서 매우 효과적으로 만들었다. 그러나 합성곱의 기본 원리는 일반적인 이미지에만 제한되지 않는다. CNN은 오디오 신호, 시계열 측정값, 의료 체적 영상, 3차원 포인트 표현, 과학적 측정 데이터, 공간 센서 데이터 등 다양한 형태의 구조화된 데이터를 처리할 수 있다. 이미지 이외의 데이터에 CNN을 적용하려면 각 데이터 도메인의 구조적 특성에 맞게 합성곱 연산을 조정해야 한다.

합성곱의 근본적인 장점은 공유 파라미터(Shared Parameter)를 통해 국소적인 관계를 식별할 수 있다는 점이다. 합성곱 필터는 입력의 국소 영역을 관찰하고 해당 영역에서 발견된 패턴을 기반으로 특징 반응(Feature Response)을 생성한다. 동일한 필터가 서로 다른 위치에 반복적으로 적용되므로 네트워크는 절대적인 위치와 관계없이 유사한 패턴을 인식할 수 있다. 이러한 특성은 평행 이동 등변성(Translation Equivariance)으로 알려져 있으며, 의미 있는 정보가 순서화되거나 공간적으로 구조화된 입력 전체에 분포하는 경우 유용하다.

CNN을 기존 이미지 이외의 데이터에 적용하면 입력 표현에 따라 합성곱 차원의 의미가 달라진다. 이미지에서는 차원이 높이와 너비를 나타낸다. 오디오 신호에서는 1차원 합성곱(1D Convolution)이 시간 축을 따라 연산을 수행한다. 체적 의료 영상에서는 3차원 합성곱(3D Convolution)이 공간적 깊이, 높이, 너비를 따라 연산한다. 다차원 과학 데이터에서는 여러 물리적 차원이나 측정 차원에 걸쳐 합성곱을 수행할 수 있다. 수학적 연산의 기본 원리는 유사하지만, 국소 영역의 의미와 해석은 달라진다.

1차원 합성곱 신경망(One-dimensional Convolutional Neural Network, 1D CNN)은 순차적인 신호를 처리하는 데 특히 중요하다. 이미지의 높이와 너비를 따라 연산하는 2차원 CNN과 달리, 1D CNN은 하나의 정렬된 차원을 따라 합성곱 필터를 적용한다. 이 차원은 시간, 주파수, 센서 측정값 또는 다른 순차적 변수를 나타낼 수 있다. 각 필터는 시퀀스 내부의 국소 패턴을 식별하므로 인접한 관측값 사이에 의미 있는 관계가 존재하는 애플리케이션에 적합하다.

일반적인 1D CNN은 합성곱 계층(Convolutional Layer), 비선형 활성화 함수(Nonlinear Activation Function), 정규화 계층(Normalization Layer), 선택적인 풀링 연산으로 구성된다. 합성곱 계층은 국소적인 패턴을 추출하고, 비선형 활성화 함수는 네트워크가 복잡한 관계를 모델링할 수 있도록 한다. 풀링이나 스트라이드 합성곱(Strided Convolution)은 시퀀스 길이를 줄이고 실질적인 수용 영역(Receptive Field)을 확대한다. 여러 계층을 거치면서 저수준 신호 패턴은 점차 분류, 회귀 또는 이상 탐지를 지원하는 고수준 표현으로 변환된다.

오디오 처리(Audio Processing)에서 CNN은 원시 파형(Raw Waveform)이나 스펙트로그램(Spectrogram)과 같은 변환된 표현을 직접 처리할 수 있다. 원시 오디오는 시간에 따라 진폭이 연속적으로 변화하는 1차원 시계열 신호이다. 1D CNN은 신호에서 국소적인 파형 패턴, 순간적인 이벤트, 시간적 구조를 직접 학습할 수 있다. 그러나 원시 파형으로부터 유용한 주파수 관련 특징을 학습하려면 신중하게 설계된 아키텍처와 충분한 학습 데이터가 필요할 수 있다.

스펙트로그램 기반 CNN은 오디오 이해를 위한 또 다른 효과적인 접근 방식이다. 스펙트로그램은 시간과 주파수에 따른 신호 에너지의 분포를 표현한다. 일반적으로 단시간 푸리에 변환(Short-Time Fourier Transform, STFT)을 사용하여 생성하며, 이 과정에서는 신호를 서로 중첩되는 구간으로 분할하고 각 구간의 주파수 성분을 계산한다. 이렇게 생성된 표현은 2차원 입력으로 취급할 수 있으므로 기존 2D CNN 아키텍처를 활용하여 시간-주파수 패턴(Time-Frequency Pattern)을 추출할 수 있다.

멜 스펙트로그램(Mel Spectrogram)은 인간의 청각 특성을 고려한 주파수 척도로 정보를 표현하기 때문에 음성 및 오디오 분류에서 자주 사용된다. 멜 척도(Mel Scale)는 인간의 청각이 더 민감한 주파수 영역에서 높은 해상도를 제공한다. 멜 스펙트로그램으로 학습된 CNN은 음성 음소, 환경 소리, 음악적 특성, 음향 이벤트와 관련된 패턴을 학습할 수 있다. 이러한 접근 방식은 음성 인식 구성 요소, 소리 분류, 오디오 이벤트 탐지에 널리 사용된다.

음성 처리(Speech Processing)에서 CNN은 음성학적 구조(Phonetic Structure)에 해당하는 국소적인 음향 패턴을 식별할 수 있다. 그러나 음성에는 장기적인 시간적 의존성이 포함되어 있으며, 발화의 의미는 소리와 단어의 순서에 따라 달라진다. 따라서 CNN은 순환 신경망(Recurrent Neural Network), 시간 합성곱 네트워크(Temporal Convolutional Network), 주의 기반 아키텍처(Attention-based Architecture)와 결합되는 경우가 많다. 이러한 결합은 국소적인 음향 특징 추출을 더 넓은 시간적 및 언어적 문맥과 통합할 수 있도록 한다.

시간 합성곱 네트워크(Temporal Convolutional Network, TCN)는 더 긴 순차적 의존성을 모델링하기 위해 1차원 합성곱을 확장한 구조이다. 일반적으로 인과 합성곱(Causal Convolution), 팽창 합성곱(Dilated Convolution), 잔차 연결(Residual Connection)을 사용한다. 인과 합성곱은 특정 시간 단계의 예측이 현재 및 이전 관측 정보에만 의존하도록 보장한다. 이는 실시간 처리 중 미래 정보를 사용할 수 없는 온라인 예측(Online Prediction)에 필수적이다.

팽창 합성곱은 파라미터 수를 비례적으로 증가시키지 않으면서 수용 영역을 확장한다. 커널 요소 사이에 간격을 도입함으로써 합성곱 필터는 더 큰 시간 간격으로 떨어져 있는 관측값에 접근할 수 있다. 팽창률을 점진적으로 증가시키는 여러 계층을 사용하면 단기 및 장기 패턴을 모두 포착할 수 있다. 이러한 접근 방식은 오디오 생성, 센서 예측, 산업 모니터링 및 기타 순차적 애플리케이션에 유용하다.

CNN은 시계열 분석(Time-series Analysis)에도 폭넓게 활용된다. 시계열 데이터는 일반적으로 일정한 간격으로 순차적으로 수집된 관측값으로 구성된다. 온도 측정값, 진동 신호, 금융 지표, 에너지 소비량, 장비 원격 측정 데이터, 생리학적 측정값 등이 그 예이다. CNN은 분류와 예측에 유용한 국소적인 추세, 주기적 구조, 급격한 변화, 특징적인 신호 패턴을 식별할 수 있다.

산업 시스템에서 시계열 CNN은 회전 기계의 진동 및 전류 측정값을 처리할 수 있다. 진동 패턴의 변화는 베어링 마모, 불균형, 정렬 불량, 기계적 손상을 나타낼 수 있다. 1D CNN은 과거 운전 데이터로부터 판별력 있는 신호 특징을 학습하고 기계 상태를 분류할 수 있다. 충분히 대표성 있는 데이터로 학습하면 이러한 모델은 예지 보전(Predictive Maintenance)과 조기 고장 탐지를 지원할 수 있다.

다중 채널 시계열 데이터(Multichannel Time-series Data)는 서로 다른 센서나 측정 변수를 나타내는 추가적인 차원을 포함한다. 예를 들어 산업용 기계는 온도, 압력, 진동, 전류, 회전 속도 측정값을 동시에 제공할 수 있다. CNN은 이러한 채널을 함께 처리하여 측정값 사이의 관계를 식별할 수 있다. 이때 채널 차원은 공간적인 색상 채널이 아니라 서로 다른 입력 변수를 나타내므로 전처리와 채널 해석 과정에서 각 센서의 물리적 의미를 반영해야 한다.

시계열 분류(Time-series Classification)와 예측(Time-series Forecasting)은 서로 다른 출력 구조를 요구한다. 분류 모델은 전체 시퀀스 또는 특정 시간 구간을 나타내는 범주를 예측한다. 예측 모델은 과거 관측값을 기반으로 미래 값을 추정한다. CNN 기반 예측 아키텍처는 합성곱 필터를 사용하여 시간적 패턴을 추출하고 이를 미래 예측값으로 변환한다. 모델이 시간 순서를 유지하면서 미래 관측값을 사용하지 않고 작동해야 하는 경우 팽창 합성곱과 인과 합성곱이 특히 유용하다.

CNN은 의료 및 과학 장비에서 생성되는 구조화된 데이터도 처리할 수 있다. 심전도(Electrocardiogram, ECG), 뇌전도(Electroencephalogram, EEG), 근전도(Electromyography, EMG) 신호는 생리학적 시계열 데이터의 대표적인 사례이다. 1차원 CNN은 심장 리듬, 뇌 활동 패턴, 근육 활성화와 관련된 파형 특성을 학습할 수 있다. 이러한 표현은 신호 분류, 이벤트 탐지, 임상 의사결정 지원 연구에 활용될 수 있다.

의료 영상(Medical Imaging)에서 CNN은 기존의 2차원 사진을 넘어 체적 및 다차원 표현으로 확장된다. 컴퓨터 단층촬영(Computed Tomography, CT)과 자기공명영상(Magnetic Resonance Imaging, MRI)은 내부 해부학적 구조를 표현하는 공간적으로 연관된 슬라이스 시퀀스를 생성한다. 3D CNN은 이러한 체적 데이터를 함께 처리하여 인접한 슬라이스 사이의 관계를 보존할 수 있다. 이는 해부학적 연속성, 종양 형태, 병리학적 영역의 공간적 범위를 이해하는 데 중요하다.

의료 영상은 여러 영상 모달리티나 영상 시퀀스를 포함할 수도 있다. 예를 들어 MRI 검사에는 T1 강조 영상(T1-weighted), T2 강조 영상(T2-weighted) 및 기타 대조 영상이 포함될 수 있다. CNN 아키텍처는 별도의 분기를 통해 이러한 모달리티를 처리하거나 여러 입력 채널로 결합할 수 있다. 다중 모달 특징 융합(Multimodal Feature Fusion)을 통해 모델은 상호 보완적인 해부학적 정보와 병리학적 정보를 활용할 수 있다. 그러나 전처리 과정에서 해상도, 정렬, 영상 획득 프로토콜의 차이를 해결해야 한다.

정규 격자를 벗어난 영역에서도 CNN의 원리를 포인트 클라우드(Point Cloud)와 3차원 기하 데이터에 적용할 수 있다. 포인트 클라우드는 공간 좌표의 집합으로 객체나 환경을 표현하며, 경우에 따라 색상, 강도 또는 기타 속성을 포함한다. 이미지와 달리 포인트 클라우드는 자연스럽게 정렬된 격자 구조를 갖지 않는다. 포인트는 불규칙하게 샘플링될 수 있으며 동일한 객체도 서로 다른 포인트 분포로 표현될 수 있다. 따라서 적절한 이웃 표현이 없다면 기존 합성곱을 직접 적용할 수 없다.

포인트 클라우드 네트워크(Point Cloud Network)는 개별 포인트 주변에 국소 이웃 영역(Local Neighborhood)을 구성하여 이러한 문제를 해결한다. 네트워크는 기하학적 관계, 학습된 가중치 또는 국소 특징 변환을 사용하여 인접 포인트의 정보를 집계한다. 일부 아키텍처는 포인트 클라우드를 정규화된 3차원 격자로 변환하기 위해 복셀화(Voxelization)를 사용하며, 이를 통해 기존 3D 합성곱을 적용할 수 있다. 다른 접근 방식은 기하학적 정보를 보존하기 위해 포인트 이웃에서 직접 연산하는 특수 연산자를 사용한다.

복셀 기반 CNN(Voxel-based CNN)은 3차원 공간을 정규 격자 형태의 체적 셀로 변환한다. 각 복셀은 포인트의 존재 여부 또는 관련 기하학적 특징을 저장한다. 이후 3D CNN은 이러한 표현에서 공간적 패턴을 추출할 수 있다. 복셀화는 합성곱 적용을 단순화하지만 양자화 오차(Quantization Error)를 발생시킬 수 있으며, 높은 공간 해상도에서는 상당한 메모리를 요구한다. 희소 합성곱(Sparse Convolution) 기법은 관련 영역이나 점유된 공간만 처리함으로써 이러한 한계를 해결한다.

희소 합성곱은 자율주행과 로보틱스와 같은 3차원 인식 시스템에서 특히 중요하다. LiDAR 센서는 일반적으로 공간 전체에 희소하고 불균일하게 분포된 포인트 클라우드를 생성한다. 밀집 합성곱(Dense Convolution)을 사용하여 전체 3차원 체적을 처리하면 상당한 연산 자원이 낭비될 수 있다. 희소 합성곱 아키텍처는 점유된 복셀과 관련 이웃 영역에 연산을 집중함으로써 불필요한 연산을 줄인다.

CNN은 그래프 구조 데이터(Graph-structured Data)에도 적용할 수 있지만, 입력에 불규칙한 관계가 존재하는 경우 그래프 신경망(Graph Neural Network)이 더 적합한 경우가 많다. 그래프는 노드(Node)와 에지(Edge)로 구성되며, 노드는 개체를 나타내고 에지는 개체 사이의 관계를 나타낸다. 기존 합성곱은 정규화된 이웃 구조를 가정하지만 그래프에서는 각 노드가 서로 다른 수의 이웃을 가질 수 있다. 그래프 합성곱 네트워크(Graph Convolutional Network)는 연결된 노드의 정보를 결합함으로써 이러한 불규칙한 구조로 특징 집계를 확장한다.

CNN과 그래프 신경망의 관계는 두 아키텍처 모두 국소 정보 집계(Local Information Aggregation)와 공유 변환 함수를 기반으로 한다는 점에서 중요하다. 정규화된 이미지 격자에서는 인접 픽셀의 공간적 관계가 예측 가능하므로 표준 합성곱을 효율적으로 적용할 수 있다. 그래프에서는 이웃 구조를 명시적으로 표현하거나 학습해야 한다. 따라서 그래프 기반 접근 방식은 불규칙한 관계 영역으로 국소 특징 처리를 확장한 형태로 이해할 수 있다.

과학적 컴퓨팅(Scientific Computing) 분야에서도 합성곱 아키텍처를 활용할 수 있는 기회가 확대되고 있다. 물리 시뮬레이션과 환경 모델은 온도, 압력, 속도, 밀도 및 기타 물리량을 나타내는 구조화된 필드를 생성한다. CNN은 인접한 위치 사이의 관계를 학습하고 이러한 필드의 복잡한 변환을 근사할 수 있다. 또한 수치 시뮬레이션 파이프라인의 일부를 가속하거나 공간적으로 분포된 물리 시스템의 변화를 예측하는 데 사용할 수 있다.

예를 들어 유체 역학(Fluid Dynamics) 시뮬레이션은 공간 격자에 걸쳐 속도장(Velocity Field)과 압력장(Pressure Field)을 생성한다. CNN 기반 모델은 물리적 상태 사이의 매핑을 학습하고 유체 거동의 변화를 근사할 수 있다. 특정 애플리케이션에서는 이러한 모델이 기존 수치 해석 솔버보다 빠른 예측을 제공할 수 있다. 그러나 물리적 일관성, 경계 조건(Boundary Condition), 보존 법칙(Conservation Law), 서로 다른 시뮬레이션 환경에 대한 일반화 능력을 신중하게 고려해야 한다.

원격 탐사(Remote Sensing)와 지리 공간 분석(Geospatial Analysis)에서도 기존 사진을 넘어선 CNN 활용이 이루어지고 있다. 위성 및 항공 센서는 여러 파장 대역에 걸친 정보를 포함하는 다중분광(Multispectral) 및 초분광(Hyperspectral) 데이터를 수집한다. 이러한 입력은 일반적인 RGB 이미지의 세 개 채널보다 훨씬 많은 수십 개 또는 수백 개의 채널을 포함할 수 있다. CNN은 식생, 수역, 토양 상태, 도시 구조, 환경 변화와 관련된 스펙트럼 및 공간 패턴을 학습할 수 있다.

다중분광 CNN(Multispectral CNN)은 공간적 특징 추출과 스펙트럼 정보를 결합할 수 있다. 기존 2D 합성곱은 서로 다른 스펙트럼 대역을 입력 채널로 취급하며, 더 특수화된 아키텍처는 3차원 또는 스펙트럼-공간 합성곱(Spectral-spatial Convolution)을 사용할 수 있다. 이러한 모델은 일반적인 RGB 이미지에서는 시각적으로 유사하게 보이는 물질과 표면 상태를 구별할 수 있다. 성능은 센서 보정, 대기 보정, 공간 해상도, 정답 데이터의 품질에 따라 달라진다.

초분광 영상(Hyperspectral Imaging)은 인접한 파장 대역 사이에 높은 상관관계가 존재하기 때문에 추가적인 과제를 발생시킨다. 모든 대역을 독립적으로 처리하면 연산 비용이 증가하고 중복 정보가 발생할 수 있다. CNN 아키텍처는 스펙트럼 차원 축소(Spectral Dimensionality Reduction), 그룹 합성곱(Grouped Convolution), 3차원 스펙트럼-공간 연산을 사용하여 의미 있는 관계를 효율적으로 포착할 수 있다. 이러한 기법은 농업, 광물 탐사, 환경 모니터링, 산업용 재료 검사에 유용하다.

CNN은 이벤트 기반 카메라(Event-based Camera)에서 생성되는 데이터도 처리할 수 있다. 일정한 시간 간격으로 전체 이미지를 촬영하는 기존 카메라와 달리, 이벤트 카메라는 개별 픽셀 위치에서 발생하는 밝기 변화만 보고한다. 출력은 공간 좌표, 타임스탬프, 극성 정보를 포함하는 비동기 이벤트 스트림(Asynchronous Event Stream)이다. 이벤트 데이터는 CNN으로 처리하기 전에 이벤트 프레임(Event Frame), 복셀 격자(Voxel Grid), 시간 표면(Time Surface)과 같은 구조화된 표현으로 변환할 수 있다.

이벤트 기반 CNN 처리는 고속 움직임 분석과 까다로운 조명 조건에서 특히 유용하다. 이벤트 카메라는 전체 프레임을 연속적으로 기록하는 대신 변화에 반응하기 때문에 높은 시간 해상도와 중복 정보 감소라는 장점을 제공할 수 있다. 이벤트 표현을 처리하는 CNN은 움직임 추정, 객체 추적, 제스처 인식, 로봇 인식을 지원할 수 있다. 그러나 이벤트 표현의 설계와 다른 센서와의 동기화는 여전히 중요한 엔지니어링 과제이다.

로보틱스에서 CNN은 여러 유형의 센서 데이터를 처리하여 환경 인식과 의사결정을 지원할 수 있다. RGB 카메라는 외형 정보를 제공하고, 깊이 센서는 기하학적 측정값을 제공하며, LiDAR는 공간 거리 관측값을 제공하고, 관성 측정 장치(Inertial Measurement Unit, IMU)는 움직임과 관련된 정보를 제공한다. 각 센서는 서로 다른 구조와 샘플링 특성을 가진 데이터를 생성한다. CNN 기반 특징 추출은 이러한 표현에 맞게 조정할 수 있으며, 이후 생성된 특징은 다중 모달 융합 아키텍처(Multimodal Fusion Architecture)를 통해 결합할 수 있다.

센서 융합(Sensor Fusion)은 신뢰할 수 있는 인식을 위해 시각적 외형 이상의 정보가 필요한 피지컬 AI 시스템에서 특히 중요하다. 산업 환경에서 작동하는 로봇은 객체를 인식하고, 거리를 추정하며, 움직임을 판단하고, 주변 장비와의 관계를 이해해야 할 수 있다. CNN은 개별 센서 모달리티에서 특징을 추출하고, 융합 모듈(Fusion Module)은 상호 보완적인 정보를 공통 표현으로 결합한다. 이후 시간적 처리를 통해 환경이 시간에 따라 어떻게 변화하는지 추적할 수 있다.

CNN과 다중 모달 아키텍처의 통합은 개별 데이터 유형을 넘어서는 적용 가능성을 확장한다. 하나의 모델이 카메라 이미지, 오디오 신호, 시계열 측정값, 깊이 맵, 텍스트 설명을 결합할 수 있다. 각 모달리티는 해당 데이터에 특화된 인코더를 사용할 수 있으며, 오디오 또는 시계열 신호에는 1D CNN, 이미지에는 2D CNN, 체적 데이터에는 3D CNN을 적용할 수 있다. 이후 생성된 특징 표현은 주의 메커니즘(Attention Mechanism), 연결(Concatenation), 학습 가능한 융합 메커니즘을 통해 정렬하고 통합할 수 있다.

이미지 이외의 데이터에 CNN을 학습시키려면 데이터 표현과 전처리(Data Preprocessing)를 신중하게 고려해야 한다. 순차적 신호는 정규화, 필터링, 리샘플링, 윈도우 분할이 필요할 수 있다. 체적 데이터는 공간적 리샘플링과 복셀 정규화가 필요할 수 있다. 포인트 클라우드는 좌표 정규화와 이웃 영역 구성이 필요할 수 있다. 다중분광 데이터는 대역 보정과 차원 축소가 필요할 수 있다. 전처리 파이프라인은 원본 측정값의 물리적 의미와 구조적 관계를 보존해야 한다.

합성곱 차원의 선택은 입력 데이터의 구조를 반영해야 한다. 1차원 합성곱은 정렬된 시퀀스에 적합하고, 2차원 합성곱은 정규화된 공간 격자에 적합하며, 3차원 합성곱은 체적 또는 시공간 데이터에 유용하다. 입력이 불규칙하거나 희소하거나 그래프 구조를 가지거나 비동기적으로 수집되는 경우에는 특수한 아키텍처가 필요할 수 있다. 올바른 데이터 표현을 선택하는 것은 단순히 네트워크 깊이나 파라미터 수를 증가시키는 것보다 더 중요할 때가 많다.

평가 역시 대상 데이터 도메인에 맞게 조정해야 한다. 오디오 분류에서는 정확도, 정밀도, 재현율, F1 점수, 이벤트 기반 탐지 지표를 사용할 수 있다. 시계열 예측에서는 평균 절대 오차(Mean Absolute Error, MAE), 평균 제곱근 오차(Root Mean Squared Error, RMSE), 작업별 예측 지표를 사용할 수 있다. 의료 세그멘테이션에서는 다이스 유사도(Dice Similarity)와 체적 교집합 대비 합집합(Volumetric Intersection over Union)을 사용할 수 있다. 포인트 클라우드 분류와 세그멘테이션에는 기하학적 및 포인트 수준 평가 지표가 필요하다. 이러한 지표는 예측 품질뿐 아니라 실제 운영 요구사항도 반영해야 한다.

CNN이 고주파 센서 스트림이나 다차원 데이터를 처리하는 경우 배포 고려사항이 특히 중요해진다. 큰 시간적 윈도우와 체적 텐서는 메모리 사용량과 추론 지연 시간을 증가시킬 수 있다. 효율적인 합성곱 연산, 특징 차원 축소, 양자화, 가지치기, 하드웨어별 최적화를 통해 실행 효율성을 개선할 수 있다. 실시간 시스템에서는 센서 동기화, 데이터 버퍼링, 전처리 지연 시간, 실제 활용 가능한 예측 결과를 생성하는 데 필요한 시간도 고려해야 한다.

궁극적으로 CNN은 단순한 이미지 처리 네트워크가 아니라 구조화된 데이터에서 국소 패턴을 학습하기 위한 범용 아키텍처로 이해해야 한다. 합성곱 연산을 시간적, 스펙트럼, 체적, 기하학적, 관계적 표현에 맞게 조정함으로써 CNN 기반 시스템은 기존 이미지의 범위를 넘어 다양한 정보를 처리할 수 있다. 이러한 능력은 오디오 지능, 시계열 분석, 의료 영상, 과학적 컴퓨팅, 원격 탐사, 산업 모니터링, 여러 센서 모달리티를 지능적인 인식과 의사결정으로 통합하는 피지컬 AI 시스템을 위한 중요한 기반을 제공한다.
