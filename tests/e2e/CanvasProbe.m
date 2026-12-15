#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

// Inspect WebKit's feature switches on this runner only.
@interface WKPreferences (Probe)
+ (NSArray *)_features;
- (BOOL)_isEnabledForFeature:(id)feature;
- (void)_setEnabled:(BOOL)value forFeature:(id)feature;
@end

@interface Observer : NSObject <WKNavigationDelegate>
@end
@implementation Observer
- (void)webView:(WKWebView *)web didFinishNavigation:(WKNavigation *)nav {
    NSString *source = [NSString stringWithContentsOfFile:@"tests/e2e/focus.js" encoding:NSUTF8StringEncoding error:nil];
    NSString *script = [NSString stringWithFormat:@"(function(){%@})", source];
    [web evaluateJavaScript:[script stringByAppendingString:@"('2d',1)"] completionHandler:^(id value, NSError *error){
        NSLog(@"PROBE 2D %@ %@", [[value description] stringByReplacingOccurrencesOfString:@"\n" withString:@""],error);
        [web evaluateJavaScript:[script stringByAppendingString:@"('direct',4)"] completionHandler:^(id trace, NSError *error){
            NSLog(@"PROBE direct %@ %@", [[trace description] stringByReplacingOccurrencesOfString:@"\n" withString:@""],error);
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW,NSEC_PER_SEC),dispatch_get_main_queue(),^{
                [web evaluateJavaScript:@"[lost,gl.isContextLost()]" completionHandler:^(id state, NSError *e){
                    NSLog(@"PROBE state %@ %@",[[state description] stringByReplacingOccurrencesOfString:@"\n" withString:@""],e);
                    exit(0);
                }];
            });
        }];
    }];
}
@end

int main(int argc, char **argv){
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        WKWebViewConfiguration *config = [WKWebViewConfiguration new];
        NSString *mode = @(argv[1]);
        for(id feature in [WKPreferences _features]){
            NSString *key = [feature valueForKey:@"key"];
            if (![key containsString:@"UseGPUProcessFor"]) continue;
            if ([key containsString:@"DOMRendering"] && ![mode isEqualToString:@"default"])
                [config.preferences _setEnabled:[mode isEqualToString:@"on"] forFeature:feature];
            NSLog(@"PROBE %@ %@ %d",mode,key,[config.preferences _isEnabledForFeature:feature]);
        }
        NSRect rect=NSMakeRect(0,0,800,600);
        NSWindow *window=[[NSWindow alloc] initWithContentRect:rect styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
        WKWebView *view=[[WKWebView alloc] initWithFrame:rect configuration:config];
        Observer *delegate=[Observer new];
        view.navigationDelegate=delegate;
        window.contentView=view;
        [window makeKeyAndOrderFront:nil];
        [view loadHTMLString:@"<!doctype html><body></body>" baseURL:nil];
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW,50*NSEC_PER_SEC),dispatch_get_main_queue(),^{NSLog(@"PROBE timeout");exit(1);});
        [NSApp run];
        NSLog(@"%@ %@",window,delegate);
    }
}
