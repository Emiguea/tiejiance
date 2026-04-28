import sqlite3
import os
import json
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import DATABASE_CONFIG, ensure_dirs


class DefectDatabase:
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            ensure_dirs()
            self.db_path = DATABASE_CONFIG['db_path']
        else:
            self.db_path = db_path
        
        self._create_tables()
    
    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _create_tables(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                image_path TEXT NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                total_defects INTEGER DEFAULT 0,
                total_defect_area REAL DEFAULT 0.0,
                defect_ratio REAL DEFAULT 0.0,
                detection_time TIMESTAMP NOT NULL,
                model_used TEXT,
                result_image_path TEXT,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS defects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER NOT NULL,
                defect_index INTEGER NOT NULL,
                area INTEGER NOT NULL,
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                center_x REAL NOT NULL,
                center_y REAL NOT NULL,
                bbox_x1 INTEGER NOT NULL,
                bbox_y1 INTEGER NOT NULL,
                bbox_x2 INTEGER NOT NULL,
                bbox_y2 INTEGER NOT NULL,
                defect_type TEXT DEFAULT 'unknown',
                confidence REAL DEFAULT 1.0,
                FOREIGN KEY (detection_id) REFERENCES detection_records (id),
                UNIQUE (detection_id, defect_index)
            )
        ''')
        
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_detection_time ON detection_records(detection_time)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_image_name ON detection_records(image_name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_defects_detection_id ON defects(detection_id)')
        
        conn.commit()
        conn.close()
    
    def save_detection_record(
        self,
        image_name: str,
        image_path: str,
        image_size: Tuple[int, int],
        defects: List[Dict],
        defect_ratio: float,
        model_used: str = 'DeepLabV3+',
        result_image_path: Optional[str] = None,
        notes: Optional[str] = None
    ) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        total_defects = len(defects)
        total_defect_area = sum(d['area'] for d in defects) if defects else 0
        
        cursor.execute('''
            INSERT INTO detection_records 
            (image_name, image_path, image_width, image_height, total_defects, 
             total_defect_area, defect_ratio, detection_time, model_used, 
             result_image_path, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            image_name,
            image_path,
            image_size[1],
            image_size[0],
            total_defects,
            total_defect_area,
            defect_ratio,
            datetime.now(),
            model_used,
            result_image_path,
            notes
        ))
        
        detection_id = cursor.lastrowid
        
        for defect in defects:
            cursor.execute('''
                INSERT INTO defects 
                (detection_id, defect_index, area, x, y, width, height, 
                 center_x, center_y, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                detection_id,
                defect['id'],
                defect['area'],
                defect['x'],
                defect['y'],
                defect['width'],
                defect['height'],
                defect['center_x'],
                defect['center_y'],
                defect['bbox'][0],
                defect['bbox'][1],
                defect['bbox'][2],
                defect['bbox'][3]
            ))
        
        conn.commit()
        conn.close()
        
        return detection_id
    
    def get_detection_record(self, detection_id: int) -> Optional[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM detection_records WHERE id = ?', (detection_id,))
        row = cursor.fetchone()
        
        if row is None:
            conn.close()
            return None
        
        record = dict(row)
        
        cursor.execute('SELECT * FROM defects WHERE detection_id = ? ORDER BY defect_index', (detection_id,))
        defect_rows = cursor.fetchall()
        
        defects = []
        for defect_row in defect_rows:
            defects.append({
                'id': defect_row['defect_index'],
                'area': defect_row['area'],
                'x': defect_row['x'],
                'y': defect_row['y'],
                'width': defect_row['width'],
                'height': defect_row['height'],
                'center_x': defect_row['center_x'],
                'center_y': defect_row['center_y'],
                'bbox': (defect_row['bbox_x1'], defect_row['bbox_y1'], 
                         defect_row['bbox_x2'], defect_row['bbox_y2'])
            })
        
        record['defects'] = defects
        
        conn.close()
        return record
    
    def get_all_detection_records(
        self,
        limit: Optional[int] = None,
        offset: int = 0
    ) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        query = '''
            SELECT id, image_name, image_path, image_width, image_height,
                   total_defects, total_defect_area, defect_ratio, detection_time,
                   model_used, result_image_path, notes
            FROM detection_records
            ORDER BY detection_time DESC
        '''
        
        if limit is not None:
            query += f' LIMIT {limit} OFFSET {offset}'
        
        cursor.execute(query)
        rows = cursor.fetchall()
        
        records = []
        for row in rows:
            records.append(dict(row))
        
        conn.close()
        return records
    
    def search_detection_records(
        self,
        image_name: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        has_defects: Optional[bool] = None,
        limit: Optional[int] = None
    ) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        conditions = []
        params = []
        
        if image_name:
            conditions.append('image_name LIKE ?')
            params.append(f'%{image_name}%')
        
        if start_time:
            conditions.append('detection_time >= ?')
            params.append(start_time)
        
        if end_time:
            conditions.append('detection_time <= ?')
            params.append(end_time)
        
        if has_defects is not None:
            if has_defects:
                conditions.append('total_defects > 0')
            else:
                conditions.append('total_defects = 0')
        
        query = '''
            SELECT id, image_name, image_path, image_width, image_height,
                   total_defects, total_defect_area, defect_ratio, detection_time,
                   model_used, result_image_path, notes
            FROM detection_records
        '''
        
        if conditions:
            query += ' WHERE ' + ' AND '.join(conditions)
        
        query += ' ORDER BY detection_time DESC'
        
        if limit is not None:
            query += f' LIMIT {limit}'
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        records = []
        for row in rows:
            records.append(dict(row))
        
        conn.close()
        return records
    
    def update_notes(self, detection_id: int, notes: str) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('UPDATE detection_records SET notes = ? WHERE id = ?', (notes, detection_id))
        
        updated = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return updated
    
    def delete_detection_record(self, detection_id: int) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM defects WHERE detection_id = ?', (detection_id,))
        cursor.execute('DELETE FROM detection_records WHERE id = ?', (detection_id,))
        
        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return deleted
    
    def get_statistics(self) -> Dict:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) as total FROM detection_records')
        total_records = cursor.fetchone()['total']
        
        cursor.execute('SELECT COUNT(*) as with_defects FROM detection_records WHERE total_defects > 0')
        with_defects = cursor.fetchone()['with_defects']
        
        cursor.execute('SELECT AVG(defect_ratio) as avg_ratio FROM detection_records')
        avg_ratio = cursor.fetchone()['avg_ratio'] or 0.0
        
        cursor.execute('SELECT SUM(total_defects) as total_defects FROM detection_records')
        total_defects_count = cursor.fetchone()['total_defects'] or 0
        
        conn.close()
        
        return {
            'total_records': total_records,
            'with_defects': with_defects,
            'without_defects': total_records - with_defects,
            'average_defect_ratio': avg_ratio,
            'total_defects_detected': total_defects_count
        }
