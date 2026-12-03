# -*- coding: utf-8 -*-
"""Convert a LAS well log to georeferenced XYZ samples using REAL wellpath survey.

Requires true MD, Easting, Northing, TVD in survey and user confirmation that
LAS depth is MD. No inferred/fabricated coordinates and no extrapolation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from variogram_core import read_data


def combine_las_survey(las_path: str, survey_path: str, out_path: str,
                       property_name: str,
                       survey_md: str='MD',survey_x: str='X',
                       survey_y: str='Y',survey_tvd: str='TVD',
                       las_depth: str='DEPT (m)',
                       depth_is_md: bool=False) -> pd.DataFrame:
    if not depth_is_md:
        raise ValueError('Phải xác nhận LAS DEPT là Measured Depth (MD) trước khi ghép khảo sát quỹ đạo giếng.')
    las=read_data(las_path)
    if not las.format.startswith('LAS'):
        raise ValueError('File nguồn không phải LAS.')
    if las_depth not in las.frame or property_name not in las.frame:
        raise ValueError('Không tìm thấy cột chiều sâu/thuộc tính trong LAS. Các cột: '+', '.join(las.frame.columns))
    survey=pd.read_csv(survey_path,encoding='utf-8-sig')
    names=[survey_md,survey_x,survey_y,survey_tvd]
    if any(x not in survey for x in names):
        raise ValueError('Khảo sát giếng phải có bốn cột: '+', '.join(names))
    sv=survey[names].apply(pd.to_numeric,errors='coerce').dropna().sort_values(survey_md)
    if sv[survey_md].duplicated().any():
        raise ValueError('MD khảo sát bị trùng: cần xử lý trước khi nội suy quỹ đạo.')
    if len(sv)<2 or sv[survey_md].max()<=sv[survey_md].min():
        raise ValueError('Wellpath survey phải có ít nhất hai MD khác nhau.')
    # Avoid mixing feet and meters silently: coordinates should be in consistent length units.
    log=las.frame[[las_depth,property_name]].copy()
    log.columns=['MD','Property']
    log=log.apply(pd.to_numeric,errors='coerce').dropna()
    log=log[np.isfinite(log.MD)&np.isfinite(log.Property)]
    if log.empty:
        raise ValueError('Không có giá trị thuộc tính LAS hợp lệ sau khi loại NULL.')
    inside=log.MD.between(sv[survey_md].iloc[0],sv[survey_md].iloc[-1],inclusive='both')
    log=log.loc[inside].copy()
    if log.empty:
        raise ValueError('Survey không bao phủ chiều sâu có mẫu hợp lệ; không extrapolate XYZ.')
    for col,out in [(survey_x,'X'),(survey_y,'Y'),(survey_tvd,'Zcoord_TVD')]:
        log[out]=np.interp(log['MD'].to_numpy(),sv[survey_md].to_numpy(),sv[col].to_numpy())
    table=log[['X','Y','Zcoord_TVD','Property','MD']].reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(out_path,index=False,encoding='utf-8-sig')
    return table


def main():
    p=argparse.ArgumentParser(description='Nối LAS với wellpath survey thật để tạo XYZ + Property.')
    p.add_argument('--las',required=True,help='File LAS của giếng')
    p.add_argument('--survey',required=True,help='CSV survey có MD,X,Y,TVD')
    p.add_argument('--property',required=True,help='Tên cột thuộc tính y như trong file LAS')
    p.add_argument('--output',required=True,help='Tên file CSV sẽ xuất')
    p.add_argument('--confirm-las-depth-is-md',action='store_true',help='Xác nhận DEPT của LAS là MD, không phải TVD')
    a=p.parse_args()
    df=combine_las_survey(a.las,a.survey,a.output,a.property,
                          depth_is_md=a.confirm_las_depth_is_md)
    print(f'Xuất {len(df)} mẫu hợp lệ: {a.output}')
    print('Lưu ý: một đường giếng đơn không cung cấp đủ độ phủ không gian để tin vào Kriging thể tích. '
          'Cần tập hợp nhiều giếng nếu mục tiêu là dự báo vỉa 3D.')

if __name__=='__main__':
    main()
