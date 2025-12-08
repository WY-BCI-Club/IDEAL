import os
import numpy as np
import torch
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
import lightgbm as lgb
from scipy.stats import truncnorm
from NN import cross_modal_dynamic_transfer_learning
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

# 配置日志（保留原格式，便于调试）
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局参数（严格适配SEED-V数据集，避免硬编码冲突）
EEG_CHANNELS = 62  # SEED-V标准EEG通道数
EYE_FEATURES = 33  # SEED-V标准眼动特征数
SIMILARITY_THRESHOLD = 0.82  # 降低离群点阈值，提升增强成功率
MAX_ATTEMPTS = 100  # 减少无效尝试，提升效率


def filter_outliers(original, augmented, similarity_threshold=SIMILARITY_THRESHOLD):
    """通过余弦相似度过滤离群点（修复单维度数据reshape问题）"""
    # 处理1D特征场景，避免reshape报错
    original_reshaped = original.reshape(1, -1) if original.ndim == 1 else original
    augmented_reshaped = augmented.reshape(1, -1) if augmented.ndim == 1 else augmented
    sim = cosine_similarity(original_reshaped, augmented_reshaped)[0][0]
    return sim >= similarity_threshold

def eeg_physiological_augment(sample):
    """EEG数据增强（动态适配特征维度，避免硬编码错误）"""
    n_features = len(sample)
    logger.debug(f"EEG样本特征数: {n_features}")

    # 基于固定通道数反推时间步长（适配SEED-V数据格式）
    try:
        TIME_STEPS = n_features // EEG_CHANNELS
        # 若特征数无法整除通道数，强制截断（确保reshape成功）
        if EEG_CHANNELS * TIME_STEPS != n_features:
            logger.warning(f"EEG特征数{n_features}无法整除通道数{EEG_CHANNELS}，强制截断适配")
            sample = sample[:EEG_CHANNELS * (n_features // EEG_CHANNELS)]
            eeg_seq = sample.reshape(EEG_CHANNELS, n_features // EEG_CHANNELS)
        else:
            eeg_seq = sample.reshape(EEG_CHANNELS, TIME_STEPS)
    except Exception as e:
        # 极端情况：按1D特征增强，避免程序崩溃
        logger.warning(f"EEG reshape失败: {e}，采用1D增强模式")
        eeg_seq = sample.reshape(-1, 1)
        TIME_STEPS = 1

    # 生理噪声模拟（降低强度，减少特征失真）
    fs = 200  # SEED-V采样频率
    t = np.arange(TIME_STEPS) / fs
    power_line_noise = 0.015 * np.random.uniform(0.6, 1.4) * np.sin(2 * np.pi * 50 * t)  #工频噪声
    emg_noise = truncnorm.rvs(-1.2, 1.2, loc=0, scale=0.05 * np.std(eeg_seq), size=eeg_seq.shape)

    # 时间拉伸（缩小范围，避免特征变形）
    stretch_factor = np.random.uniform(0.95, 1.05)
    new_time_steps = int(TIME_STEPS * stretch_factor)
    augmented_seq = np.zeros_like(eeg_seq)

    for ch in range(eeg_seq.shape[0]):
        interp = np.interp(
            np.linspace(0, TIME_STEPS - 1, new_time_steps),
            np.arange(TIME_STEPS),
            eeg_seq[ch]
        )
        # 确保输出维度与原始一致
        augmented_seq[ch] = interp[:TIME_STEPS] if new_time_steps >= TIME_STEPS else \
            np.pad(interp, (0, TIME_STEPS - new_time_steps), mode='reflect')
    # 叠加噪声并返回
    augmented_seq += power_line_noise[np.newaxis, :] + emg_noise
    return augmented_seq.flatten().astype(np.float32)

def eye_physiological_augment(sample, eye_features=EYE_FEATURES, shift_range=0.03, scale_range=(0.97, 1.03)):
    """眼动数据增强（适配特征维度，降低扰动强度）"""
    # 特征数适配（避免因微小维度差异报错）
    if len(sample) != eye_features:
        logger.warning(f"眼动样本特征数应为{eye_features}，实际为{len(sample)}，强制适配")
        if len(sample) < eye_features:
            sample = np.pad(sample, (0, eye_features - len(sample)), mode='constant')
        else:
            sample = sample[:eye_features]

    # 降低扰动强度，提升增强样本质量
    feature_range = np.max(sample) - np.min(sample) if np.max(sample) != np.min(sample) else 1.0
    shift = np.random.uniform(-shift_range, shift_range) * feature_range  # 偏移量
    scale = np.random.uniform(*scale_range)  # 缩放系数
    # 减少非线性扰动比例（从5%→3%）
    nonlinear_mask = np.random.choice([0, 1], size=eye_features, p=[0.97, 0.03])
    nonlinear_perturb = 0.008 * nonlinear_mask * (sample ** 2) * np.random.choice([-1, 1], size=eye_features)

    # 截断到原始范围，避免异常值
    augmented = sample * scale + shift + nonlinear_perturb
    return np.clip(augmented, np.min(sample) * 1.1, np.max(sample) * 1.1)

def get_class_counts(labels, num_classes):
    """获取每个类别的样本数量（处理无效标签）"""
    labels = np.asarray(labels, dtype=np.int64)
    # 过滤负标签和超范围标签
    valid_labels = labels[(labels >= 0) & (labels < num_classes)]
    if len(valid_labels) == 0:
        return {c: 0 for c in range(num_classes)}
    counts = np.bincount(valid_labels, minlength=num_classes)
    return {c: counts[c] for c in range(num_classes)}

def calculate_augment_counts(class_counts):
    """计算需要增强的样本数量（降低目标倍数，减少噪声）"""
    valid_counts = {c: cnt for c, cnt in class_counts.items() if cnt > 0}
    if not valid_counts:
        raise ValueError("所有类别均无有效样本")

    max_count = max(valid_counts.values())
    target_num = int(np.ceil(max_count * 1.7))  # 目标倍数从1.5→1.2，减少过度增强
    augment_counts = {}

    for c in class_counts:
        if class_counts[c] == 0:
            augment_counts[c] = 0
        else:
            # 增强数量不超过原始样本数，避免噪声主导
            augment_counts[c] = target_num - class_counts[c]
            #augment_counts[c] = max(augment_counts[c], 0)

    return augment_counts, target_num

def balanced_augment_samples(samples, labels, eeg_dim, num_classes, num_aug_per_sample=3, max_attempts=MAX_ATTEMPTS):
    labels = np.asarray(labels, dtype=np.int64)
    samples = np.asarray(samples, dtype=np.float32)

    if len(samples) == 0 or len(labels) == 0:
        logger.warning("无样本可增强，返回原始数据")
        return samples, labels

    valid_mask = (labels >= 0) & (labels < num_classes)
    valid_samples = samples[valid_mask]
    valid_labels = labels[valid_mask]
    if len(valid_samples) == 0:
        logger.warning("所有样本标签无效，返回原始数据")
        return samples, labels

    class_groups = {c: valid_samples[valid_labels == c] for c in range(num_classes) if np.sum(valid_labels == c) > 0}
    class_counts = {c: len(class_groups[c]) if c in class_groups else 0 for c in range(num_classes)}
    logger.info(f"原始类别分布: {class_counts}")

    try:
        augment_counts, target_num = calculate_augment_counts(class_counts)
    except ValueError as e:
        logger.error(f"增强数量计算失败: {e}，返回原始样本")
        return valid_samples, valid_labels
    logger.info(
        f"最高样本数量: {max(class_counts.values())}，目标数量: {target_num}（1.2倍），需增强数量: {augment_counts}")

    all_augmented = []
    all_aug_labels = []

    for c in range(num_classes):
        if c not in class_groups:
            logger.info(f"类别{c}: 原始样本数为0，不进行增强")
            continue

        original_samples = class_groups[c]
        need = augment_counts[c]
        aug_samples = []
        attempts = 0

        while len(aug_samples) < need:
            idx = np.random.choice(len(original_samples))
            raw_sample = original_samples[idx]

            try:
                eeg_part = raw_sample[:eeg_dim]
                eye_part = raw_sample[eeg_dim:]
            except IndexError as e:
                logger.warning(f"类别{c}特征拆分失败: {e}，跳过该样本")
                attempts += 1
                continue

            try:
                aug_eeg = eeg_physiological_augment(eeg_part)
                aug_eye = eye_physiological_augment(eye_part)
                augmented_sample = np.hstack([aug_eeg, aug_eye])

                if filter_outliers(raw_sample, augmented_sample):
                    aug_samples.append(augmented_sample)
            except Exception as e:
                logger.warning(f"类别{c}增强失败: {str(e)[:60]}，重试")

            attempts += 1

        combined = np.vstack([original_samples, aug_samples]) if len(aug_samples) > 0 else original_samples
        if len(combined) < target_num:
            logger.warning(f"类别{c}: 增强后样本数{len(combined)} < 目标数{target_num}，保留现有样本")

        logger.info(f"类别{c}处理完成: 原始{len(original_samples)} + 增强{len(aug_samples)} = 共{len(combined)}个")
        all_augmented.append(combined)
        all_aug_labels.append(np.full(len(combined), c, dtype=np.int64))

    if not all_augmented:
        logger.warning("无有效增强样本，返回原始有效样本")
        return valid_samples, valid_labels

    final_samples = np.vstack(all_augmented)
    final_labels = np.hstack(all_aug_labels).astype(np.int64)
    final_counts = get_class_counts(final_labels, num_classes)
    logger.info(f"增强后总样本数: {len(final_samples)}，类别分布: {final_counts}")

    return final_samples, final_labels

def process_labels(labels: np.ndarray) -> np.ndarray:
    """确保标签为整数离散类别（保留原逻辑，修复重复编码）"""
    flat_labels = labels.flatten()

    # 若标签已为有效整数，直接返回
    if np.issubdtype(flat_labels.dtype, np.integer) and np.min(flat_labels) >= 0:
        logger.debug("标签已为有效整数类型，无需编码")
        return flat_labels.reshape(labels.shape).astype(int)

    # 标签编码（记录映射关系）
    le = LabelEncoder()
    try:
        flat_labels = le.fit_transform(flat_labels)
        logger.info(f"标签编码映射: {dict(zip(le.classes_, range(len(le.classes_))))}")
    except Exception as e:
        logger.error(f"标签编码失败: {e}，强制转换为整数")
        flat_labels = flat_labels.astype(int)

    # 过滤负标签
    flat_labels[flat_labels < 0] = 0
    return flat_labels.reshape(labels.shape).astype(int)

def normalize_per_subject(data: np.ndarray) -> np.ndarray:
    """对每个受试者的数据单独归一化（保留原逻辑，处理3D数据）"""
    normalized = []
    for subj_data in data:
        # 处理3D数据（SEED-V部分数据为[样本数, 时间步, 特征数]）
        if subj_data.ndim == 3:
            logger.debug(f"被试数据为3D格式，展平为2D（样本数×总特征数）")
            subj_data = subj_data.reshape(subj_data.shape[0], -1)
        # 归一化（避免标准差为0的情况）
        subj_data = subj_data.astype(np.float32)
        scaler = StandardScaler()
        try:
            normalized_data = scaler.fit_transform(subj_data)
        except ValueError as e:
            logger.warning(f"被试数据归一化失败: {e}，使用原始数据")
            normalized_data = subj_data
        normalized.append(normalized_data.astype(np.float32))
    return np.array(normalized)

def load_all_modalities(session_ids, dir_path: str = "SEED-V_sessions") -> tuple:
    """加载多个会话的EEG、Eye数据及标签并合并（完全保留你提供的正确逻辑）"""
    all_eeg_data = []
    all_eye_data = []
    all_labels = []
    for session_id in session_ids:
        eeg_path = os.path.join(dir_path, f"SEED-V-EEG-session{session_id}.npy")
        eye_path = os.path.join(dir_path, f"SEED-V-Eye-session{session_id}.npy")
        label_path = os.path.join(dir_path, f"SEED-V-label-session{session_id}.npy")

        # 严格检查文件存在性，缺失则抛出错误
        for path in [eeg_path, eye_path, label_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"缺失文件: {path}")

        # 加载数据（保留allow_pickle=True，适配SEED-V格式）
        eeg_data = np.load(eeg_path, allow_pickle=True)
        eye_data = np.load(eye_path, allow_pickle=True)
        eeg_data = normalize_per_subject(eeg_data)
        eye_data = normalize_per_subject(eye_data)
        labels = np.load(label_path, allow_pickle=True)

        # 标签预处理（与后续流程统一）
        labels = process_labels(labels)

        # 追加到列表（按会话维度暂存）
        all_eeg_data.append(eeg_data)
        all_eye_data.append(eye_data)
        all_labels.append(labels)

    # 合并多个会话的数据（按被试的样本维度合并，保留原逻辑）
    merged_eeg = np.concatenate(all_eeg_data, axis=1)
    merged_eye = np.concatenate(all_eye_data, axis=1)
    merged_labels = np.concatenate(all_labels, axis=1)
    return merged_eeg, merged_eye, merged_labels

def train_models_get_probs(eeg_train, eye_train, y_train, eeg_test, eye_test, num_classes=3):
    """每个模态（EEG、EYE、融合）各训练3个模型，共9个模型"""
    # 数据展平处理
    eeg_train = eeg_train.reshape(eeg_train.shape[0], -1) if eeg_train.ndim > 2 else eeg_train
    eeg_test = eeg_test.reshape(eeg_test.shape[0], -1) if eeg_test.ndim > 2 else eeg_test
    eye_train = eye_train.reshape(eye_train.shape[0], -1) if eye_train.ndim > 2 else eye_train
    eye_test = eye_test.reshape(eye_test.shape[0], -1) if eye_test.ndim > 2 else eye_test
    fusion_train = np.hstack((eeg_train, eye_train))
    fusion_test = np.hstack((eeg_test, eye_test))

    prob_list = []  # 存储9个模型的预测概率

    # -------------------------- EEG模态（3个模型） --------------------------
    # 1.1 EEG随机森林
    eeg_rf = RandomForestClassifier(
        n_estimators=150, max_depth=None, min_samples_split=2,
        random_state=42, n_jobs=-1
    )
    eeg_rf.fit(eeg_train, y_train)
    prob_list.append(eeg_rf.predict_proba(eeg_test))

    # 1.2 EEG极端随机树
    eeg_et = ExtraTreesClassifier(
        n_estimators=150, max_depth=None, min_samples_split=2,
        bootstrap=False, random_state=42, n_jobs=-1
    )
    eeg_et.fit(eeg_train, y_train)
    prob_list.append(eeg_et.predict_proba(eeg_test))

    # 1.3 EEG优化的LightGBM
    eeg_lgb = lgb.LGBMClassifier(
        objective="multiclass", num_class=num_classes,
        n_estimators=200, max_depth=6, learning_rate=0.05,
        num_leaves=31, random_state=42, verbose=-1
    )
    eeg_lgb.fit(eeg_train, y_train)
    prob_list.append(eeg_lgb.predict_proba(eeg_test))

    # -------------------------- 眼动模态（3个模型） --------------------------
    # 2.1 眼动随机森林
    eye_rf = RandomForestClassifier(
        n_estimators=150, max_depth=None, min_samples_split=2,
        random_state=42, n_jobs=-1
    )
    eye_rf.fit(eye_train, y_train)
    prob_list.append(eye_rf.predict_proba(eye_test))

    # 2.2 眼动极端随机树
    eye_et = ExtraTreesClassifier(
        n_estimators=150, max_depth=None, min_samples_split=2,
        bootstrap=False, random_state=42, n_jobs=-1
    )
    eye_et.fit(eye_train, y_train)
    prob_list.append(eye_et.predict_proba(eye_test))

    # 2.3 眼动优化的LightGBM
    eye_lgb = lgb.LGBMClassifier(
        objective="multiclass", num_class=num_classes,
        n_estimators=200, max_depth=6, learning_rate=0.05,
        num_leaves=31, random_state=42, verbose=-1
    )
    eye_lgb.fit(eye_train, y_train)
    prob_list.append(eye_lgb.predict_proba(eye_test))

    # -------------------------- 融合模态（3个模型） --------------------------
    # 3.1 融合随机森林
    fusion_rf = RandomForestClassifier(
        n_estimators=150, max_depth=None, min_samples_split=2,
        random_state=42, n_jobs=-1
    )
    fusion_rf.fit(fusion_train, y_train)
    prob_list.append(fusion_rf.predict_proba(fusion_test))

    # 3.2 融合极端随机树
    fusion_et = ExtraTreesClassifier(
        n_estimators=150, max_depth=None, min_samples_split=2,
        bootstrap=False, random_state=42, n_jobs=-1
    )
    fusion_et.fit(fusion_train, y_train)
    prob_list.append(fusion_et.predict_proba(fusion_test))

    # 3.3 融合优化的LightGBM
    fusion_lgb = lgb.LGBMClassifier(
        objective="multiclass", num_class=num_classes,
        n_estimators=200, max_depth=6, learning_rate=0.05,
        num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbose=-1
    )
    fusion_lgb.fit(fusion_train, y_train)
    prob_list.append(fusion_lgb.predict_proba(fusion_test))

    return prob_list  # 共9个模型的预测概率




def calculate_prob_weighted_consistency(prob_list, modal_weights=[0.25, 0.35, 0.4]):
    """计算概率加权一致性分数（保留原逻辑，修复权重归一化）"""
    model_weights = np.array([
        modal_weights[0]/3, modal_weights[0]/3, modal_weights[0]/3,
        modal_weights[1]/3, modal_weights[1]/3, modal_weights[1]/3,
        modal_weights[2]/3, modal_weights[2]/3, modal_weights[2]/3
    ])
    # 强制权重归一化，避免浮点误差
    model_weights = model_weights / model_weights.sum()
    assert abs(model_weights.sum() - 1) < 1e-6, "模型权重总和必须为1"

    prob_array = np.array(prob_list)
    K, N, C = prob_array.shape
    if K != 9:
        raise ValueError(f"需输入9个模型的概率，当前输入：{prob_array.shape}")

    weighted_probs = np.zeros((N, C))
    raw_consistency = np.zeros(N)
    for i in range(N):
        sample_weighted = np.sum(prob_array[:, i, :] * model_weights.reshape(-1, 1), axis=0)
        weighted_probs[i] = sample_weighted
        raw_consistency[i] = sample_weighted.max()

    return raw_consistency, weighted_probs


def find_optimal_threshold(consistency_scores, step=0.001):
    """寻找最优阈值（完全保留你提供的原逻辑）"""
    a = 1.2 - consistency_scores.mean()  # 动态a值
    # 归一化
    score_min = consistency_scores.min()
    score_max = consistency_scores.max()
    if score_max - score_min < 1e-9:
        consistency_scores = np.full_like(consistency_scores, 0.5)
    else:
        consistency_scores = (consistency_scores - score_min) / (score_max - score_min)

    N = len(consistency_scores)
    thresholds = np.arange(0.5, 0.9, step)
    maxP_list = []

    for threshold in thresholds:
        mask = consistency_scores >= threshold
        selected_count = np.sum(mask)
        if selected_count == 0:
            maxP = 0.0
        else:
            C = selected_count / N
            C_penalized = C - C ** 3
            M = np.mean(consistency_scores[mask])
            maxP = (1 - a) * C_penalized + a * M
        maxP_list.append(maxP)

    optimal_maxP = np.max(maxP_list)
    optimal_indices = np.where(maxP_list == optimal_maxP)[0]
    optimal_idx = optimal_indices[0] if len(optimal_indices) > 0 else 0
    return thresholds[optimal_idx], maxP_list[optimal_idx], consistency_scores >= thresholds[optimal_idx]


def filter_multimodal_consistent(eeg_train, eye_train, y_train, eeg_test, eye_test, y_test, num_classes=5):
    """多模态一致性筛选（按类别单独筛选）"""
    # 展平训练/测试数据，避免3D格式报错
    eeg_train_flat = eeg_train.reshape(eeg_train.shape[0], -1) if eeg_train.ndim > 2 else eeg_train
    eye_train_flat = eye_train.reshape(eye_train.shape[0], -1) if eye_train.ndim > 2 else eye_train
    eeg_test_flat = eeg_test.reshape(eeg_test.shape[0], -1) if eeg_test.ndim > 2 else eeg_test
    eye_test_flat = eye_test.reshape(eye_test.shape[0], -1) if eye_test.ndim > 2 else eye_test
    y_train_flat = y_train.flatten() if y_train.ndim > 1 else y_train
    y_test_flat = y_test.flatten() if y_test.ndim > 1 else y_test

    # 获取模型概率分布
    prob_list = train_models_get_probs(
        eeg_train_flat, eye_train_flat, y_train_flat,
        eeg_test_flat, eye_test_flat,
        num_classes=num_classes
    )

    # 计算一致性分数
    consistency_scores, weighted_probs = calculate_prob_weighted_consistency(prob_list)
    pseudo_labels = weighted_probs.argmax(axis=1)

    # 初始化筛选掩码
    filter_mask = np.zeros_like(y_test_flat, dtype=bool)

    # 按类别单独筛选
    for c in range(num_classes):
        # 获取当前类别的样本索引
        class_indices = np.where(pseudo_labels == c)[0]
        if len(class_indices) == 0:
            logger.info(f"类别{c}没有预测样本，跳过筛选")
            continue

        # 提取当前类别的一致性分数
        class_consistency = consistency_scores[class_indices]

        # 为当前类别寻找最优阈值
        if len(class_consistency) == 1:
            # 只有一个样本时直接保留
            class_filter_mask = np.array([True])
            optimal_thresh = 0.0
        else:
            optimal_thresh, _, class_filter_mask = find_optimal_threshold(class_consistency)

        # 应用当前类别的筛选结果
        filter_mask[class_indices[class_filter_mask]] = True
        logger.info(
            f"类别{c} - 最优阈值: {optimal_thresh:.4f}, 筛选样本数: {np.sum(class_filter_mask)}/{len(class_indices)}")

    # 获取筛选结果
    filtered_indices = np.where(filter_mask)[0]
    # 处理3D测试数据格式
    filtered_eeg = eeg_test[filtered_indices] if eeg_test.ndim == 2 else eeg_test[:, filtered_indices, :]
    filtered_eye = eye_test[filtered_indices] if eye_test.ndim == 2 else eye_test[:, filtered_indices, :]
    filtered_pseudo = pseudo_labels[filtered_indices] if len(filtered_indices) > 0 else np.array([], dtype=int)
    filtered_true = y_test_flat[filtered_indices] if len(filtered_indices) > 0 else np.array([], dtype=int)

    # 计算类别分布
    class_counts = np.bincount(filtered_true, minlength=num_classes) if len(filtered_true) > 0 else np.zeros(
        num_classes, dtype=int)

    logger.info(f"总筛选样本数: {len(filtered_eeg)}/{len(y_test)}")

    return filtered_eeg, filtered_eye, filtered_pseudo, class_counts, filtered_indices, filtered_true


def main(session_ids=[1, 2, 3]):
    """主函数（保留原流程，修复数据格式适配）"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    # 数据路径与会话配置（与你提供的逻辑一致）
    dir_path = "SEED-V_sessions"

    try:
        # 加载SEED-V数据（完全使用你提供的正确读取逻辑）
        logger.info(f"加载会话{session_ids}的SEED-V数据...")
        eeg_data, eye_data, labels = load_all_modalities(session_ids, dir_path)
        NUM_SUBJECTS = len(eeg_data)  # 从数据动态获取被试数
        NUM_CLASSES = len(np.unique(labels))  # 从数据动态获取类别数
        logger.info(f"数据加载完成 - 被试数: {NUM_SUBJECTS}, 类别数: {NUM_CLASSES}")
    except Exception as e:
        logger.error(f"数据加载失败: {str(e)}，程序退出")
        return

    # 数据归一化（保留原逻辑）
    #eeg_norm = normalize_per_subject(eeg_data)
    #eye_norm = normalize_per_subject(eye_data)
    #logger.info(f"数据归一化完成 - EEG形状: {eeg_norm.shape}, Eye形状: {eye_norm.shape}")
    eeg_norm = eeg_data
    eye_norm = eye_data
    logger.info(f"总共有 {NUM_SUBJECTS} 个被试参与留一法测试")
    subject_accuracies = []

    # 实验参数（保留原配置）
    config = {
        "augment_num": 2,
        "num_epochs": 200,
        "lr": 0.0015
    }

    for test_subj in range(0, 16):
        logger.info(f"\n===== 测试被试: {test_subj + 1} =====")
        train_indices = [i for i in range(NUM_SUBJECTS) if i != test_subj]

        # 收集训练数据（保留原逻辑）
        train_eeg_list = [eeg_norm[i] for i in train_indices]
        train_eye_list = [eye_norm[i] for i in train_indices]
        train_labels_list = [labels[i].astype(int) for i in train_indices]

        # 合并训练数据（处理空数据情况）
        train_eeg_all = np.vstack([d for d in train_eeg_list if len(d) > 0])
        train_eye_all = np.vstack([d for d in train_eye_list if len(d) > 0])
        train_labels_all = np.hstack([l for l in train_labels_list if len(l) > 0])

        # 处理测试数据（保留原逻辑）
        test_eeg_norm = eeg_norm[test_subj]
        test_eye_norm = eye_norm[test_subj]
        test_labels = labels[test_subj].astype(int)

        augmented_multimodal, augmented_labels = None, None

        w = 1 #是否进行域扩展
        if w == 1:
            # 多模态筛选（保留原逻辑）
            logger.info("\n===== 多模态一致性筛选 =====")
            filtered_eeg, filtered_eye, pseudo_labels, class_counts, filtered_indices, filtered_true = filter_multimodal_consistent(
                eeg_train=train_eeg_all,
                eye_train=train_eye_all,
                y_train=train_labels_all,
                eeg_test=test_eeg_norm,
                eye_test=test_eye_norm,
                y_test=test_labels,
                num_classes=NUM_CLASSES
            )

            logger.info(f"筛选样本数: {len(filtered_eeg)}/{len(test_labels)}")
            logger.info("筛选样本类别分布:")
            for c in range(NUM_CLASSES):
                if len(filtered_eeg) > 0:
                    logger.info(f"  类别{c}: {class_counts[c]}个 ({class_counts[c] / len(filtered_eeg):.1%})")
                else:
                    logger.info(f"  类别{c}: 0个")

            if len(filtered_eeg) > 0:
                filter_acc = accuracy_score(filtered_true, pseudo_labels)
                logger.info(f"筛选样本准确率: {filter_acc:.4f}")

            if filtered_eeg is not None and len(filtered_eeg) > 0:
                logger.info("\n===== 对高置信样本增强 =====")
                # 展平筛选后的多模态数据
                filtered_eeg_flat = filtered_eeg.reshape(filtered_eeg.shape[0], -1) if filtered_eeg.ndim > 2 else filtered_eeg
                filtered_eye_flat = filtered_eye.reshape(filtered_eye.shape[0], -1) if filtered_eye.ndim > 2 else filtered_eye
                filtered_multimodal = np.hstack([filtered_eeg_flat, filtered_eye_flat])
                eeg_dim = filtered_eeg_flat.shape[1]  # 动态获取EEG维度

                augmented_multimodal, augmented_labels = balanced_augment_samples(
                    samples=filtered_multimodal,
                    labels=pseudo_labels,
                    eeg_dim=eeg_dim,
                    num_classes=NUM_CLASSES,
                    num_aug_per_sample=config["augment_num"]
                )

            # 合并训练集（保留原逻辑）
            if augmented_multimodal is not None and len(augmented_multimodal) > 0:
                eeg_dim_train = train_eeg_all.shape[1] if train_eeg_all.ndim == 2 else train_eeg_all.shape[2]
                aug_eeg = augmented_multimodal[:, :eeg_dim_train]
                aug_eye = augmented_multimodal[:, eeg_dim_train:]
                train_eeg_list.append(aug_eeg)
                train_eye_list.append(aug_eye)
                train_labels_list.append(augmented_labels)

        # 最终训练数据（保留原逻辑，处理空数据）
        train_eeg = np.vstack([d for d in train_eeg_list if len(d) > 0])
        train_eye = np.vstack([d for d in train_eye_list if len(d) > 0])
        train_labels = np.hstack([l for l in train_labels_list if len(l) > 0])
        # 生成域标签（修复增强样本域标签逻辑）
        train_domain_labels = []
        for subj in train_indices:
            subj_len = len(train_eeg_list[train_indices.index(subj)])
            train_domain_labels.extend([subj] * subj_len)
        if augmented_multimodal is not None and len(augmented_multimodal) > 0:
            train_domain_labels.extend([test_subj] * len(augmented_labels))
        train_domain_labels = np.array(train_domain_labels, dtype=int) if train_domain_labels else np.array([])

        logger.info(
            f"训练集规模 - EEG: {train_eeg.shape}, EYE: {train_eye.shape}, "
            f"标签: {train_labels.shape}, 域标签: {train_domain_labels.shape}"
        )

        # 过滤无效标签（保留原逻辑）
        valid_train_mask = (train_labels >= 0) & (train_labels < NUM_CLASSES)
        valid_test_mask = (test_labels >= 0) & (test_labels < NUM_CLASSES)
        if not np.any(valid_train_mask) or not np.any(valid_test_mask):
            logger.warning(f"被试 {test_subj + 1} 存在无效标签，跳过")
            continue

        # 应用过滤掩码（保留原逻辑）
        train_eeg = train_eeg[valid_train_mask]
        train_eye = train_eye[valid_train_mask]
        train_labels = train_labels[valid_train_mask]
        train_domain_labels = train_domain_labels[valid_train_mask] if len(train_domain_labels) > 0 else np.array([])
        test_eeg = test_eeg_norm[valid_test_mask]
        test_eye = test_eye_norm[valid_test_mask]
        test_labels = test_labels[valid_test_mask]

        # 转换为张量（保留原逻辑）
        train_eeg = torch.tensor(train_eeg, dtype=torch.float32).to(device)
        train_eye = torch.tensor(train_eye, dtype=torch.float32).to(device)
        train_labels = torch.tensor(train_labels, dtype=torch.long).to(device)
        train_domain_labels = torch.tensor(train_domain_labels, dtype=torch.long).to(device) if len(train_domain_labels) > 0 else torch.tensor([], dtype=torch.long).to(device)
        test_eeg = torch.tensor(test_eeg, dtype=torch.float32).to(device)
        test_eye = torch.tensor(test_eye, dtype=torch.float32).to(device)
        test_labels = torch.tensor(test_labels, dtype=torch.long).to(device)

        # 训练模型（保留原逻辑）
        try:
            accuracy, best_epoch, _ = cross_modal_dynamic_transfer_learning(
                train_eeg=train_eeg,
                train_eye=train_eye,
                train_labels=train_labels,
                train_domain_labels=train_domain_labels,
                test_eeg=test_eeg,
                test_eye=test_eye,
                test_labels=test_labels,
                num_epochs=config["num_epochs"],
                lr=config["lr"],
                num_domains=NUM_SUBJECTS,
                k = test_subj
            )
            subject_accuracies.append(accuracy)
            logger.info(f"被试 {test_subj + 1} 准确率: {accuracy:.4f}")

        except Exception as e:
            logger.error(f"模型训练失败: {e}")
            continue

    # 输出结果（保留原逻辑）
    if subject_accuracies:
        print(1)
        overall_acc = np.mean(subject_accuracies)
        overall_std = np.std(subject_accuracies)
        logger.info(f"\n留一法交叉验证结果 (SEED-V数据集):")
        logger.info(f"平均准确率: {overall_acc:.4f} ± {overall_std:.4f}")
        logger.info(f"各被试准确率: {[f'{acc:.4f}' for acc in subject_accuracies]}")
    else:
        logger.warning("未完成任何被试的训练!")


if __name__ == "__main__":
    # 可根据需要调整会话ID（与你提供的调用方式一致）
    #for i in range(5):
    main(session_ids=[1])
    main(session_ids=[1, 2, 3])

