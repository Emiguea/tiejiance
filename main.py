import argparse
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from config.config import ensure_dirs, PATHS
from core.defect_detector import DefectDetector
from utils.database import DefectDatabase


def print_banner():
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║           DeepLab铁质材料缺陷检测系统                             ║
║          DeepLab Iron Material Defect Detection System          ║
╠═══════════════════════════════════════════════════════════════╣
║  基于 Python + PyTorch + DeepLabV3+ + OpenCV + SQLite         ║
║  功能: 批量导入 | 像素级分割 | 面积计算 | 可视化标注 | 历史回溯   ║
╚═══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def detect_single_image(args):
    print(f"\n[*] 开始检测单张图像: {args.image}")
    
    detector = DefectDetector(model_path=args.model)
    
    try:
        result = detector.detect_single_image(
            image_path=args.image,
            threshold=args.threshold,
            save_result=not args.no_save,
            save_to_database=not args.no_db
        )
        
        if 'error' in result:
            print(f"[!] 检测失败: {result['error']}")
            return
        
        print(f"\n[+] 检测完成!")
        print(f"    图像名称: {result['image_name']}")
        print(f"    图像尺寸: {result['original_size'][0]} x {result['original_size'][1]}")
        print(f"    缺陷数量: {len(result['defects'])} 个")
        print(f"    总缺陷面积: {result['total_defect_area']} 像素")
        print(f"    缺陷占比: {result['defect_ratio']:.4%}")
        
        if result['defects']:
            print(f"\n[*] 缺陷详情:")
            for i, defect in enumerate(result['defects'], 1):
                print(f"    缺陷 {i}: 面积={defect['area']}, 位置=({defect['x']}, {defect['y']})")
        
        if result['result_image_path']:
            print(f"\n[+] 结果图像已保存至: {result['result_image_path']}")
        
        if result['detection_id']:
            print(f"[+] 检测记录ID: {result['detection_id']}")
    
    except Exception as e:
        print(f"[!] 检测过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


def detect_batch(args):
    print(f"\n[*] 开始批量检测...")
    print(f"    图像数量: {len(args.images)}")
    
    detector = DefectDetector(model_path=args.model)
    
    results = detector.detect_batch(
        image_paths=args.images,
        threshold=args.threshold,
        save_results=not args.no_save,
        save_to_database=not args.no_db
    )
    
    success_count = sum(1 for r in results if 'error' not in r)
    print(f"\n[+] 批量检测完成!")
    print(f"    成功: {success_count}/{len(results)}")
    
    for result in results:
        if 'error' in result:
            print(f"    [!] {result['image_path']}: 失败 - {result['error']}")
        else:
            print(f"    [+] {result['image_name']}: {len(result['defects'])} 个缺陷")


def detect_directory(args):
    print(f"\n[*] 开始检测目录: {args.directory}")
    
    detector = DefectDetector(model_path=args.model)
    
    try:
        results = detector.detect_from_directory(
            directory_path=args.directory,
            threshold=args.threshold,
            save_results=not args.no_save,
            save_to_database=not args.no_db
        )
        
        if not results:
            print("[!] 目录中未找到支持的图像文件")
            return
        
        success_count = sum(1 for r in results if 'error' not in r)
        print(f"\n[+] 目录检测完成!")
        print(f"    总图像数: {len(results)}")
        print(f"    成功: {success_count}")
        
        for result in results:
            if 'error' in result:
                print(f"    [!] {result['image_path']}: 失败 - {result['error']}")
            else:
                print(f"    [+] {result['image_name']}: {len(result['defects'])} 个缺陷")
    
    except Exception as e:
        print(f"[!] 检测过程中发生错误: {str(e)}")


def show_history(args):
    print(f"\n[*] 获取检测历史记录...")
    
    database = DefectDatabase()
    records = database.get_all_detection_records(limit=args.limit, offset=args.offset)
    
    if not records:
        print("[!] 暂无检测记录")
        return
    
    print(f"\n[+] 检测历史记录 (共 {len(records)} 条):")
    print("-" * 100)
    
    for record in records:
        print(f"\n  检测ID: {record['id']}")
        print(f"  图像名称: {record['image_name']}")
        print(f"  检测时间: {record['detection_time']}")
        print(f"  缺陷数量: {record['total_defects']} 个")
        print(f"  缺陷占比: {record['defect_ratio']:.4%}")
        print("-" * 60)


def search_history(args):
    print(f"\n[*] 搜索检测记录...")
    
    database = DefectDatabase()
    
    start_time = None
    if args.start_time:
        try:
            start_time = datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S')
        except ValueError:
            start_time = datetime.strptime(args.start_time, '%Y-%m-%d')
    
    end_time = None
    if args.end_time:
        try:
            end_time = datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S')
        except ValueError:
            end_time = datetime.strptime(args.end_time, '%Y-%m-%d')
    
    has_defects = None
    if args.has_defects is not None:
        has_defects = args.has_defects
    
    records = database.search_detection_records(
        image_name=args.image_name,
        start_time=start_time,
        end_time=end_time,
        has_defects=has_defects,
        limit=args.limit
    )
    
    if not records:
        print("[!] 未找到匹配的检测记录")
        return
    
    print(f"\n[+] 搜索结果 (共 {len(records)} 条):")
    for record in records:
        print(f"\n  检测ID: {record['id']}")
        print(f"  图像名称: {record['image_name']}")
        print(f"  检测时间: {record['detection_time']}")
        print(f"  缺陷数量: {record['total_defects']} 个")
        print(f"  缺陷占比: {record['defect_ratio']:.4%}")


def show_detail(args):
    print(f"\n[*] 获取检测详情, ID: {args.detection_id}")
    
    database = DefectDatabase()
    record = database.get_detection_record(args.detection_id)
    
    if record is None:
        print("[!] 未找到该检测记录")
        return
    
    print(f"\n[+] 检测详情:")
    print("=" * 60)
    print(f"  检测ID: {record['id']}")
    print(f"  图像名称: {record['image_name']}")
    print(f"  图像路径: {record['image_path']}")
    print(f"  图像尺寸: {record['image_width']} x {record['image_height']}")
    print(f"  检测时间: {record['detection_time']}")
    print(f"  使用模型: {record['model_used']}")
    print("-" * 60)
    print(f"  缺陷总数: {record['total_defects']} 个")
    print(f"  总缺陷面积: {record['total_defect_area']} 像素")
    print(f"  缺陷占比: {record['defect_ratio']:.4%}")
    
    if record['defects']:
        print("\n[*] 缺陷详情:")
        for i, defect in enumerate(record['defects'], 1):
            print(f"\n    缺陷 {i}:")
            print(f"      面积: {defect['area']} 像素")
            print(f"      位置: ({defect['x']}, {defect['y']})")
            print(f"      尺寸: {defect['width']} x {defect['height']}")
            print(f"      中心: ({defect['center_x']:.2f}, {defect['center_y']:.2f})")
    
    if record['result_image_path']:
        print(f"\n[*] 结果图像: {record['result_image_path']}")
    
    if record['notes']:
        print(f"\n[*] 备注: {record['notes']}")
    
    print("=" * 60)


def generate_report(args):
    print(f"\n[*] 生成检测报告, ID: {args.detection_id}")
    
    database = DefectDatabase()
    record = database.get_detection_record(args.detection_id)
    
    if record is None:
        print("[!] 检测记录不存在")
        return
    
    output_path = args.output
    if output_path is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = os.path.join(
            PATHS['results_dir'],
            f'report_{args.detection_id}_{timestamp}.txt'
        )
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('=' * 60 + '\n')
            f.write('铁质材料缺陷检测报告\n')
            f.write('=' * 60 + '\n\n')
            
            f.write('【基本信息】\n')
            f.write(f'  检测ID: {record["id"]}\n')
            f.write(f'  图像名称: {record["image_name"]}\n')
            f.write(f'  图像路径: {record["image_path"]}\n')
            f.write(f'  图像尺寸: {record["image_width"]} x {record["image_height"]}\n')
            f.write(f'  检测时间: {record["detection_time"]}\n')
            f.write(f'  使用模型: {record["model_used"]}\n\n')
            
            f.write('【检测结果】\n')
            f.write(f'  缺陷总数: {record["total_defects"]} 个\n')
            f.write(f'  总缺陷面积: {record["total_defect_area"]} 像素\n')
            f.write(f'  缺陷占比: {record["defect_ratio"]:.4%}\n\n')
            
            if record['defects']:
                f.write('【缺陷详情】\n')
                for i, defect in enumerate(record['defects'], 1):
                    f.write(f'\n  缺陷 {i}:\n')
                    f.write(f'    - 面积: {defect["area"]} 像素\n')
                    f.write(f'    - 位置: ({defect["x"]}, {defect["y"]})\n')
                    f.write(f'    - 尺寸: {defect["width"]} x {defect["height"]}\n')
                    f.write(f'    - 中心点: ({defect["center_x"]:.2f}, {defect["center_y"]:.2f})\n')
                    f.write(f'    - 边界框: ({defect["bbox"][0]}, {defect["bbox"][1]}) - ({defect["bbox"][2]}, {defect["bbox"][3]})\n')
            
            if record['notes']:
                f.write('\n【备注】\n')
                f.write(f'  {record["notes"]}\n')
            
            f.write('\n' + '=' * 60 + '\n')
            f.write('报告生成完毕\n')
            f.write('=' * 60 + '\n')
        
        print(f"[+] 报告已生成: {output_path}")
    except Exception as e:
        print(f"[!] 生成报告失败: {str(e)}")


def show_statistics(args):
    print(f"\n[*] 获取统计信息...")
    
    database = DefectDatabase()
    stats = database.get_statistics()
    
    print(f"\n[+] 系统统计信息:")
    print("=" * 40)
    print(f"  总检测记录数: {stats['total_records']}")
    print(f"  有缺陷的记录: {stats['with_defects']}")
    print(f"  无缺陷的记录: {stats['without_defects']}")
    print(f"  平均缺陷占比: {stats['average_defect_ratio']:.4%}")
    print(f"  总检测缺陷数: {stats['total_defects_detected']}")
    print("=" * 40)


def main():
    parser = argparse.ArgumentParser(
        description='DeepLab铁质材料缺陷检测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(title='子命令', dest='command', help='可用子命令')
    
    detect_parser = subparsers.add_parser('detect', help='检测单张图像')
    detect_parser.add_argument('image', type=str, help='输入图像路径')
    detect_parser.add_argument('--model', type=str, default=None, help='预训练模型路径')
    detect_parser.add_argument('--threshold', type=float, default=0.5, help='分割阈值 (默认: 0.5)')
    detect_parser.add_argument('--no-save', action='store_true', help='不保存结果图像')
    detect_parser.add_argument('--no-db', action='store_true', help='不保存到数据库')
    detect_parser.set_defaults(func=detect_single_image)
    
    batch_parser = subparsers.add_parser('batch', help='批量检测多张图像')
    batch_parser.add_argument('images', type=str, nargs='+', help='输入图像路径列表')
    batch_parser.add_argument('--model', type=str, default=None, help='预训练模型路径')
    batch_parser.add_argument('--threshold', type=float, default=0.5, help='分割阈值 (默认: 0.5)')
    batch_parser.add_argument('--no-save', action='store_true', help='不保存结果图像')
    batch_parser.add_argument('--no-db', action='store_true', help='不保存到数据库')
    batch_parser.set_defaults(func=detect_batch)
    
    dir_parser = subparsers.add_parser('dir', help='检测目录中的所有图像')
    dir_parser.add_argument('directory', type=str, help='输入目录路径')
    dir_parser.add_argument('--model', type=str, default=None, help='预训练模型路径')
    dir_parser.add_argument('--threshold', type=float, default=0.5, help='分割阈值 (默认: 0.5)')
    dir_parser.add_argument('--no-save', action='store_true', help='不保存结果图像')
    dir_parser.add_argument('--no-db', action='store_true', help='不保存到数据库')
    dir_parser.set_defaults(func=detect_directory)
    
    history_parser = subparsers.add_parser('history', help='查看检测历史记录')
    history_parser.add_argument('--limit', type=int, default=20, help='显示记录数量 (默认: 20)')
    history_parser.add_argument('--offset', type=int, default=0, help='偏移量 (默认: 0)')
    history_parser.set_defaults(func=show_history)
    
    search_parser = subparsers.add_parser('search', help='搜索检测记录')
    search_parser.add_argument('--image-name', type=str, help='按图像名称搜索')
    search_parser.add_argument('--start-time', type=str, help='开始时间 (格式: YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS)')
    search_parser.add_argument('--end-time', type=str, help='结束时间 (格式: YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS)')
    search_parser.add_argument('--has-defects', action='store_true', default=None, help='仅显示有缺陷的记录')
    search_parser.add_argument('--no-defects', action='store_false', dest='has_defects', help='仅显示无缺陷的记录')
    search_parser.add_argument('--limit', type=int, default=20, help='显示记录数量 (默认: 20)')
    search_parser.set_defaults(func=search_history)
    
    detail_parser = subparsers.add_parser('detail', help='查看检测详情')
    detail_parser.add_argument('detection_id', type=int, help='检测记录ID')
    detail_parser.set_defaults(func=show_detail)
    
    report_parser = subparsers.add_parser('report', help='生成检测报告')
    report_parser.add_argument('detection_id', type=int, help='检测记录ID')
    report_parser.add_argument('--output', type=str, default=None, help='输出报告路径')
    report_parser.set_defaults(func=generate_report)
    
    stats_parser = subparsers.add_parser('stats', help='查看统计信息')
    stats_parser.set_defaults(func=show_statistics)
    
    args = parser.parse_args()
    
    print_banner()
    ensure_dirs()
    
    if args.command is None:
        parser.print_help()
        return
    
    args.func(args)


if __name__ == '__main__':
    main()
