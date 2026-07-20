# -*- coding: utf-8 -*-
"""
data_loader.py
==============
NetFlow 資料載入模組。

- 提供抽象 `NetFlowLoader` 介面，方便未來擴充 nfdump / IPFIX 等格式
- 預設實作 `CSVLoader`，支援大檔案 chunk 讀取
- 若指定的路徑是資料夾，會自動合併資料夾內所有 CSV
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, List

import pandas as pd

from config import CONFIG

logger = logging.getLogger(__name__)


# 預期的原始 NetFlow 欄位（若缺失將發出警告，但不強制中斷）
EXPECTED_COLUMNS: List[str] = [
    "Flow Duration", "Total Packets", "Total Bytes", "Avg Packet Size",
    "Source Port", "Destination Port", "Protocol", "TCP Flags", "Flow Rate",
    "Source IP", "Destination IP", "Timestamp",
]


class NetFlowLoader(ABC):
    """NetFlow 載入器抽象介面。"""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """一次載入全部資料。"""
        raise NotImplementedError

    @abstractmethod
    def iter_chunks(self) -> Iterator[pd.DataFrame]:
        """以 chunk 形式迭代讀取。"""
        raise NotImplementedError


class CSVLoader(NetFlowLoader):
    """CSV 格式 NetFlow 載入器。"""

    def __init__(self, path: str | Path, chunksize: int = 200_000, encoding: str = "utf-8") -> None:
        self.path = Path(path)
        self.chunksize = chunksize
        self.encoding = encoding

    def _resolve_files(self) -> List[Path]:
        """解析輸入路徑；若為目錄則列出全部 CSV。"""
        if self.path.is_dir():
            files = sorted(self.path.glob("*.csv"))
            if not files:
                raise FileNotFoundError(f"資料夾 {self.path} 找不到任何 CSV")
            return files
        if not self.path.exists():
            raise FileNotFoundError(f"找不到檔案：{self.path}")
        return [self.path]

    def load(self) -> pd.DataFrame:
        """完整載入（合併多檔案）。"""
        files = self._resolve_files()
        dfs: List[pd.DataFrame] = []
        for f in files:
            logger.info(f"讀取檔案：{f.name}")
            dfs.append(pd.read_csv(f, encoding=self.encoding))
        df = pd.concat(dfs, ignore_index=True)
        self._validate(df)
        logger.info(f"共載入 {len(df):,} 筆 NetFlow 紀錄")
        return df

    def iter_chunks(self) -> Iterator[pd.DataFrame]:
        """以 chunk 迭代（適用大檔案）。"""
        files = self._resolve_files()
        for f in files:
            logger.info(f"chunk 讀取：{f.name}")
            for chunk in pd.read_csv(f, encoding=self.encoding, chunksize=self.chunksize):
                self._validate(chunk)
                yield chunk

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        """檢查欄位是否齊全（缺失僅 warning，不中斷）。"""
        missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        if missing:
            logger.warning(f"缺少欄位：{missing}（後續步驟可能受影響）")


# ---------- 擴充介面 skeleton ----------
class NfdumpLoader(NetFlowLoader):
    """nfdump 二進位格式載入器（skeleton，可依需求實作）。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        raise NotImplementedError("nfdump loader 尚未實作；請使用 nfdump -o csv 匯出後改用 CSVLoader")

    def iter_chunks(self) -> Iterator[pd.DataFrame]:
        raise NotImplementedError


class IPFIXLoader(NetFlowLoader):
    """IPFIX 格式載入器（skeleton）。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        raise NotImplementedError("IPFIX loader 尚未實作")

    def iter_chunks(self) -> Iterator[pd.DataFrame]:
        raise NotImplementedError


def get_loader(path: str | Path | None = None, file_format: str | None = None) -> NetFlowLoader:
    """
    Loader 工廠函式。

    Args:
        path: 輸入路徑（檔案或目錄）
        file_format: csv / nfdump / ipfix

    Returns:
        對應的 NetFlowLoader 實例
    """
    path = path or CONFIG.input_path
    file_format = (file_format or CONFIG.file_format).lower()

    if file_format == "csv":
        return CSVLoader(path, chunksize=CONFIG.chunksize, encoding=CONFIG.encoding)
    if file_format == "nfdump":
        return NfdumpLoader(path)
    if file_format == "ipfix":
        return IPFIXLoader(path)
    raise ValueError(f"不支援的格式：{file_format}")
